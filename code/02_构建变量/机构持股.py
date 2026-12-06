# %%
import pandas as pd
import numpy as np
import datetime as dt
from pandas.tseries.offsets import * # 导入 Pandas 中的日期偏移工具
from pathlib import Path
import plotly.graph_objects as go # 导入 Plotly 的图表对象模块，用于创建交互式图表
import plotly.io as pio # 导入 Plotly 的输入输出管理模块
import zipfile # 用于解压文件
pio.renderers.default = 'notebook_connected' # 设置 Plotly 图表的默认渲染方式

import os

os.chdir('/Volumes/苹果资料/mmm复现数据包')

begdate = '03/01/1980'
enddate = '12/31/2025'

path = '中间结果/00_合并原始数据/CSMAR_日个股回报率(升级测试)_1995_2026.csv'
A_share = [1,4,16,32]

# %%
#===============================================================================
# Step 1：读取并清洗A股日度行情，提取每只股票季度内最后一条可用行情及市值
#===============================================================================

# 读取数据
daily = pd.read_csv(path, parse_dates=['Trddt'], dtype={'Stkcd': str}) # 读取 CSV 文件，并将 'TRADE_DT' 列解析为日期格式
print('成功读取 CSMAR 日个股回报率数据，数据量为：', daily.shape) # 输出读取成功的信息和数据的形状

# 清洗数据，时间范围、市场范围、股票代码标准化
daily = daily[(daily['Trddt'] >= begdate) & (daily['Trddt'] <= enddate)] # 筛选指定日期范围内的数据
daily = daily[daily['Markettype'].isin(A_share)] # 筛选指定市场类型的数据
daily['Stkcd'] = daily['Stkcd'].astype(str).str.zfill(6)


### 计算一系列变量
# 计算月末日期和季末日期
daily['mdate'] = daily['Trddt'] + pd.offsets.MonthEnd(0) 
daily['qdate'] = daily['Trddt'] + pd.offsets.QuarterEnd(0)

# 计算调整后的价格、总股本和市值


### 转换为月度数据
# 排除节假日填充记录
monthly = daily.loc[daily['Filling'].isin([0, 1])]
# 提取每只股票每个月最后一条行情
monthly = (
    monthly.sort_values(['Stkcd', 'Trddt'])
    .drop_duplicates(['Stkcd', 'mdate'], keep='last')
    .reset_index(drop=True)
)


# A股总市值（百万元）
monthly['total_size'] = monthly['Dsmvtll'] / 1000

# 保留必要字段
monthly = monthly[
    ['Stkcd', 'mdate', 'qdate', 'Trddt', 'Clsprc' , 'total_size']
].copy()


###寻找季度末
qend = (
    monthly[['Stkcd','mdate','qdate']]
    .groupby(['Stkcd','qdate'])['mdate']
    .max()
    .reset_index()
)
stock_qend = pd.merge(
    monthly, qend, how='inner', on=['Stkcd','mdate','qdate'])




# %%
#===============================================================================
# Step 2：清洗基金定期报告，匹配基金管理公司，识别机构进入退出样本并统计报告机构总数
#===============================================================================

# 读取基金公告日期表
report_path = '/Volumes/苹果资料/mmm复现数据包/input/CSMAR/公募基金/基金公告日期(1998-06-30至2026-11-30).zip'

# 直接读取压缩包中的CSV文件
with zipfile.ZipFile(report_path) as z:
    fund_report = pd.read_csv(
        z.open('Fund_ReportDate.csv'),
        usecols=[
            'FundID',# 基金ID
            'ReportTypeID',# 1－第一季度；2－第二季度；3－第三季度；4－第四季度；5－半年度；6－年度；7－招募说明书；99-其他
            'EndDate',# 报告期末日期
            'DeclareDate'# 公告日期
        ],
        dtype={'FundID': str},
        parse_dates=['EndDate', 'DeclareDate']
    )


### 清洗基金公告日期表
# 筛选半年报和年报
fund_report = fund_report[
    fund_report['ReportTypeID'].isin([5, 6])
].copy()

# 筛选半年报、年报和季报
# fund_report = fund_report[
#     fund_report['ReportTypeID'].isin([1,2,3,4,5, 6])
# ].copy()

# 统一报告期字段名称
fund_report = fund_report.rename(
    columns={'EndDate': 'rdate'}
)

# 仅保留标准半年末及年末报告
fund_report = fund_report[
    (
        (fund_report['ReportTypeID'] == 5)
        & (fund_report['rdate'].dt.strftime('%m-%d') == '06-30')
    )
    |
    (
        (fund_report['ReportTypeID'] == 6)
        & (fund_report['rdate'].dt.strftime('%m-%d') == '12-31')
    )
].reset_index(drop=True)

### 读取基金主体信息表并建立映射关系
# 读取基金主体信息表
info_path = '/Volumes/苹果资料/mmm复现数据包/input/CSMAR/公募基金/基金主体信息表(1998-03-27至2026-11-27).zip'

with zipfile.ZipFile(info_path) as z:
    fund_info = pd.read_csv(
        z.open('FUND_MainInfo.csv'),
        usecols=[
            'FundID',# 基金ID
            'MasterFundCode',# 基金主代码
            'FullName',# 基金全称
            'FundCompanyID',# 基金管理公司ID
            'FundCompanyName',# 基金管理公司名称
            'InceptionDate',# 成立日期
            'CategoryID',# 基金类型ID（股票型、债券型等等）
            'Fundstatus',# [基金状态] - 发行、正常、封闭期、结束
            'IsIndexFund'# IsIndexFund [是否指数基金] - 1=是；2=否
        ],
        dtype=str
    )

fund_info.head()

# 提取基金与基金管理公司的对应关系
fund_map = fund_info[
    ['FundID', 'FundCompanyID']
].copy()

# 排除缺失或格式异常的ID
fund_map = fund_map[
    fund_map['FundID'].str.fullmatch(r'\d+', na=False)
    & fund_map['FundCompanyID'].str.fullmatch(r'\d+', na=False)
]

# 删除完全相同的映射关系
fund_map = fund_map.drop_duplicates()

# 特殊处理：该基金2026年3月23日才变更管理公司，我们的持仓数据截至 2025 年末
# 暂时保留原管理公司
fund_map = fund_map[
    ~(
        (fund_map['FundID'] == '10117620')
        & (fund_map['FundCompanyID'] == '101008')
    )
].reset_index(drop=True)


# 合并基金报告日期表和映射表
# 构建机构报告记录
fst_vint = fund_report.merge(
    fund_map,
    on='FundID',
    how='left',
    validate='many_to_one'
)

# 按实际生效日期修正管理公司归属
fst_vint.loc[
    (fst_vint['FundID'] == '10117620')
    & (fst_vint['rdate'] >= pd.Timestamp('2026-03-23')),
    'FundCompanyID'
] = '101008'


# 聚合到基金管理公司层面
company_report = (
    fst_vint[['FundCompanyID', 'rdate']]
    .drop_duplicates()
    .sort_values(['FundCompanyID', 'rdate'])
    .reset_index(drop=True)
)

###识别机构进入和退出报告样本
# 构建连续的半年度编号
company_report['period'] = (
    company_report['rdate'].dt.year * 2
    + (company_report['rdate'].dt.month == 12).astype(int)
)

# 上一期和下一期报告编号
grouped = company_report.groupby('FundCompanyID')['period']

prev_period = grouped.shift(1)
next_period = grouped.shift(-1)

# 识别进入和退出报告样本的机构
company_report['first_report'] = (
    prev_period.isna()
    | (company_report['period'] - prev_period > 1)
)

company_report['last_report'] = (
    next_period.isna()
    | (next_period - company_report['period'] > 1)
)

### 计算每个报告期的机构总数
company_report['NumInst'] = (
    company_report.groupby('rdate')['FundCompanyID']
    .transform('nunique')
)

# ==============================================================================
# Step 3：读取基金持仓，并匹配报告日期与基金管理公司
# ==============================================================================
# %%
data_dir = Path('/Volumes/苹果资料/mmm复现数据包/input/CSMAR')

use_historical_names = False       # 是否补回有效期内正式名称精确命中的持仓
compare_institution_holdings = False  # 是否用官方机构持股明细对账
# 两个开关分别控制 Step 4 的历史名称补回和 Step 5 的持仓数据对账，暂时都不执行。

fund_dir = data_dir / '公募基金'
holdings_list = []

# 批量读取股票投资明细
for zip_path in sorted(fund_dir.glob('股票投资明细表*/*.zip')):
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            if not (
                Path(member).name.startswith('Fund_Portfolio_Stock')
                and member.endswith('.csv')
            ):
                continue

            data = pd.read_csv(
                z.open(member),
                usecols=[
                    'FundID', 'ReportTypeID', 'EndDate', 'Symbol', 'StockName',
                    'Shares', 'InvestmentType', 'MarketValue',
                ],
                dtype={
                    'FundID': str, 'Symbol': str,
                    'Shares': 'float64', 'MarketValue': 'float64',
                },
                parse_dates=['EndDate'],
            )
            holdings_list.append(data.loc[data['ReportTypeID'].isin([5, 6])])

# 合并所有持仓数据
if not holdings_list:
    raise FileNotFoundError(f'没有读取到基金持仓明细：{fund_dir}')

holdings = pd.concat(holdings_list, ignore_index=True)
holdings = holdings.rename(columns={'EndDate': 'rdate'})
del holdings_list, data

# 匹配基金管理公司与报告披露日期
report_keys = ['FundID', 'rdate', 'ReportTypeID']
holdings_v1 = holdings.merge(
    fst_vint[report_keys + ['FundCompanyID', 'DeclareDate']],
    how='left',
    on=report_keys,
    validate='many_to_one',
    indicator=True,
)

# 筛选成功匹配的持仓
unmatched = holdings_v1.loc[holdings_v1['_merge'].eq('left_only')].copy()
holdings_v1 = holdings_v1.loc[
    holdings_v1['_merge'].eq('both')
].drop(columns='_merge')
del holdings

# ==============================================================================
# Step 4：匹配期末行情，再核对证券名称
# ==============================================================================
# %%
# 构建A股股票匹配表
stock_map = (
    stock_qend[['Stkcd', 'qdate', 'Trddt']]
    .rename(columns={'qdate': 'rdate'})
    .drop_duplicates()
)

name_path = data_dir.parent.parent / (
    '中间结果/00_合并原始数据/'
    'CSMAR_股票历史日行情信息表_前复权_1996_2025_合并结果.csv'
)
quote_dates = stock_map['Trddt'].unique()
name_parts = []

for part in pd.read_csv(
    name_path,
    usecols=['Symbol', 'TradingDate', 'ShortName'],
    dtype={'Symbol': 'string', 'ShortName': 'string'},
    parse_dates=['TradingDate'],
    chunksize=500_000,
):
    names = part.loc[part['TradingDate'].isin(quote_dates)].copy()
    names['Symbol'] = names['Symbol'].str.strip().str.zfill(6)
    names['ShortName'] = names['ShortName'].str.strip()
    name_parts.append(names.loc[names['ShortName'].fillna('').ne('')])

# 同一只股票在同一天有多个不同简称时，该日简称留空。
stock_names = (
    pd.concat(name_parts, ignore_index=True)
    .rename(columns={'Symbol': 'Stkcd', 'TradingDate': 'Trddt'})
    .drop_duplicates()
    .drop_duplicates(['Stkcd', 'Trddt'], keep=False)
)
stock_map = stock_map.merge(
    stock_names, on=['Stkcd', 'Trddt'], how='left', validate='many_to_one'
)

# 沿用持仓原始证券代码匹配行情，保留报告期末与实际行情日。
holdings_check = holdings_v1.rename(columns={'Symbol': 'Stkcd'}).merge(
    stock_map, on=['Stkcd', 'rdate'], how='left', validate='many_to_one'
)

def clean_name(name):
    return (
        name.astype('string')
        .fillna('')
        .str.normalize('NFKC')
        .str.replace(r'\s+', '', regex=True)
        .str.casefold()
    )

fund_name = clean_name(holdings_check['StockName'])
quote_name = clean_name(holdings_check['ShortName'])
has_quote = holdings_check['Trddt'].notna()
same_name = has_quote & fund_name.ne('') & fund_name.eq(quote_name)

# 仅对名称尚未匹配的 688 股票处理末尾 -U、-W。
check_suffix = has_quote & ~same_name & holdings_check['Stkcd'].str.fullmatch(
    r'688[0-9]{3}', na=False
)
fund_base = fund_name.loc[check_suffix].str.replace(r'-(?:u|w)$', '', regex=True)
quote_base = quote_name.loc[check_suffix].str.replace(r'-(?:u|w)$', '', regex=True)
suffix_rows = fund_base.index[fund_base.ne('') & fund_base.eq(quote_base)]
name_ok = same_name | holdings_check.index.isin(suffix_rows)

# 可选口径：同代码的历史名称须精确命中，且有效期与披露窗口重叠。
if use_historical_names:
    change_path = (
        data_dir / '上市公司基本信息变更表（1990-12-10至2026-12-31)'
        / 'STK_LISTEDCOINFOCHG.csv'
    )
    changes = pd.read_csv(
        change_path,
        usecols=['Symbol', 'SecurityID', 'ChangedItem', 'ImplementDate', 'Value_After'],
        dtype=str,
    ).rename(columns={'Symbol': 'Stkcd'})

    changes = changes.loc[
        changes['ChangedItem'].isin(['证券简称', '公司简称', '公司全称'])
    ].copy()
    changes['valid_from'] = pd.to_datetime(changes['ImplementDate'], errors='coerce')
    changes = changes.dropna(subset=['valid_from'])

    name_event_keys = ['Stkcd', 'SecurityID', 'ChangedItem']
    changes = changes.sort_values(name_event_keys + ['valid_from'])
    changes['valid_to'] = changes.groupby(name_event_keys)['valid_from'].shift(-1)
    changes['name_key'] = clean_name(changes['Value_After'])

    review = holdings_check.loc[
        has_quote & ~name_ok, ['Stkcd', 'rdate', 'DeclareDate']
    ].copy()
    review['name_key'] = fund_name.loc[review.index]
    review['window_end'] = review['DeclareDate'].where(
        review['DeclareDate'].ge(review['rdate']), review['rdate']
    )

    pairs = review.reset_index(names='holding_row').merge(
        changes.loc[
            changes['name_key'].ne(''),
            ['Stkcd', 'name_key', 'valid_from', 'valid_to'],
        ],
        on=['Stkcd', 'name_key'],
        how='inner',
    )
    valid = pairs['valid_from'].le(pairs['window_end']) & (
        pairs['valid_to'].isna() | pairs['rdate'].lt(pairs['valid_to'])
    )
    history_rows = pairs.loc[valid, 'holding_row'].unique()
    name_ok = name_ok | holdings_check.index.isin(history_rows)
    print(f'历史正式名称补回：{len(history_rows):,} 条')

# 已核实的同名港股。FundID 是库内基金编号，不是基金主代码。
case_cols = [
    'FundID', 'ReportTypeID', 'rdate', 'Stkcd', 'StockName', 'Shares', 'MarketValue',
]
foreign_cases = pd.DataFrame(
    [
        ('10460602', 6, '2019-12-31', '000921', '海信家电', 9_000, 68_849.65),
        ('10376459', 6, '2016-12-31', '601618', '中国中冶', 24_354_000, 65_790_387.55),
        ('10139296', 6, '2019-12-31', '601238', '广汽集团', 8_996_000, 78_167_143.60),
    ],
    columns=case_cols,
)
foreign_cases['rdate'] = pd.to_datetime(foreign_cases['rdate'])

case_candidates = holdings_check.loc[
    holdings_check['FundID'].isin(foreign_cases['FundID']), case_cols
].copy()
case_candidates['MarketValue'] = case_candidates['MarketValue'].round(2)
matched_cases = case_candidates.reset_index(names='holding_row').merge(
    foreign_cases, on=case_cols, how='inner', validate='many_to_one'
)
is_foreign = holdings_check.index.isin(matched_cases['holding_row'])

# 主样本，以及两批留作核查的未纳入记录。
keep = name_ok & ~is_foreign
holdings_a = holdings_check.loc[keep].reset_index(drop=True)
holdings_name_review = holdings_check.loc[has_quote & ~name_ok].copy()
holdings_no_quote = holdings_check.loc[~has_quote].copy()

n_quote = int(has_quote.sum())
n_excluded = int((has_quote & ~keep).sum())
print(f'基金报告未匹配：{len(unmatched):,} 条')
print(f'无行情候选：{len(holdings_no_quote):,} 条')
print(f'有行情、名称未通过：{len(holdings_name_review):,} 条')
print(f'名称已通过、但按核实清单剔除：{int((name_ok & is_foreign).sum()):,} 条')
print(f'最终保留：{len(holdings_a):,} 条')

if n_quote:
    print(f'排除占有行情候选比例：{n_excluded / n_quote:.2%}')
    quote_value = holdings_check.loc[has_quote, 'MarketValue'].sum()
    excluded_value = holdings_check.loc[has_quote & ~keep, 'MarketValue'].sum()
    if quote_value > 0:
        print(f'排除市值占有行情候选市值比例：{excluded_value / quote_value:.2%}')

# ==============================================================================
# Step 5：可选。用同一批基金和报告期，与机构持股明细对账
# ==============================================================================
# %%
if compare_institution_holdings:
    inst_dir = (
        data_dir / '公司研究系列-机构投资者'
        / '机构持股明细表（1998-06-30至2025-12-31）'
    )
    inst_cols = [
        'Symbol', 'EndDate', 'SystematicsID', 'FundID',
        'ShareHolderID', 'Holdshares', 'Source',
    ]
    inst_parts = []

    for zip_path in sorted(inst_dir.glob('*.zip')):
        with zipfile.ZipFile(zip_path) as z:
            for member in z.namelist():
                if not (
                    Path(member).name.startswith('INI_Holder_Detail')
                    and member.endswith('.csv')
                ):
                    continue

                detail = pd.read_csv(z.open(member), usecols=inst_cols, dtype=str)
                detail = detail.loc[
                    detail['Source'].eq('3') & detail['SystematicsID'].eq('P9401')
                ].copy()

                # 基金编号缺失时，用持股人编号尝试匹配基金报告。
                detail['FundID'] = detail['FundID'].str.strip().replace('', pd.NA)
                detail['FundID'] = detail['FundID'].fillna(
                    detail['ShareHolderID'].str.strip()
                )
                detail['rdate'] = pd.to_datetime(detail['EndDate'], errors='coerce')
                detail['Stkcd'] = detail['Symbol'].str.strip().str.zfill(6)
                detail['Shares'] = pd.to_numeric(detail['Holdshares'], errors='coerce')
                inst_parts.append(detail[['FundID', 'rdate', 'Stkcd', 'Shares']])

    if not inst_parts:
        raise FileNotFoundError(f'没有读取到机构持股明细：{inst_dir}')

    fund_dates = ['FundID', 'rdate']
    stock_dates = ['Stkcd', 'rdate']
    institution_holdings = (
        pd.concat(inst_parts, ignore_index=True)
        .drop_duplicates()
        .merge(
            holdings_v1[fund_dates].drop_duplicates(),
            on=fund_dates, how='inner', validate='many_to_one',
        )
        .merge(
            stock_map[stock_dates],
            on=stock_dates, how='inner', validate='many_to_one',
        )
    )
    institution_holdings = institution_holdings.loc[institution_holdings['Shares'].gt(0)]

    common_fund_dates = institution_holdings[fund_dates].drop_duplicates()
    main_compare = holdings_a.loc[holdings_a['Shares'].gt(0)].drop_duplicates().merge(
        common_fund_dates, on=fund_dates, how='inner', validate='many_to_one'
    )

    by_stock_main = main_compare.groupby(stock_dates).agg(
        shares_main=('Shares', 'sum'),
        n_funds_main=('FundID', 'nunique'),
    )
    by_stock_inst = institution_holdings.groupby(stock_dates).agg(
        shares_inst=('Shares', 'sum'),
        n_funds_inst=('FundID', 'nunique'),
    )

    holdings_compare = by_stock_main.join(by_stock_inst, how='outer').reset_index()
    holdings_compare['shares_diff'] = (
        holdings_compare['shares_main'].fillna(0)
        - holdings_compare['shares_inst'].fillna(0)
    )
    holdings_compare['n_funds_diff'] = (
        holdings_compare['n_funds_main'].fillna(0)
        - holdings_compare['n_funds_inst'].fillna(0)
    )

    print(f'对照覆盖的基金 × 报告期：{len(common_fund_dates):,} 组')
    print(f'对照覆盖的股票 × 报告期：{len(holdings_compare):,} 组')
