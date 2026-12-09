# %%
import pandas as pd
import numpy as np
import datetime as dt
from pandas.tseries.offsets import * # 导入 Pandas 中的日期偏移工具
from pathlib import Path
import plotly.graph_objects as go # 导入 Plotly 的图表对象模块，用于创建交互式图表
import plotly.io as pio # 导入 Plotly 的输入输出管理模块
import zipfile # 用于解压文件
pio.renderers.default = 'vscode'  # 由 VS Code 的图表扩展显示

import os

os.chdir('/Volumes/苹果资料/mmm复现数据包')

begdate = pd.Timestamp('2004-01-01')
enddate = pd.Timestamp('2025-12-31')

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

# 按终止上市生效日筛选季末股票名单
delist_path = (
    Path('input/CSMAR')
    / '公司文件(1990-12-10至2026-08-21)'
    / 'TRD_Co.csv'
)

company_status = pd.read_csv(
    delist_path,
    usecols=['Stkcd', 'Markettype', 'Statco', 'Statdt'],
    dtype={'Stkcd': 'string'},
)

# Statco = D 表示终止上市，Statdt 是状态变动日
delist_dates = (
    company_status.loc[
        company_status['Markettype'].isin(A_share)
        & company_status['Statco'].eq('D'),
        ['Stkcd', 'Statdt'],
    ]
    .set_index('Stkcd', verify_integrity=True)['Statdt']
)
delist_dates = pd.to_datetime(delist_dates, format='%Y-%m-%d', errors='raise')
if delist_dates.isna().any():
    raise ValueError('公司文件中有终止上市日期缺失的沪深股票')

# 从终止上市当期起剔除，保留退市前的历史记录
delist_date = stock_qend['Stkcd'].map(delist_dates)
delisted_at_qend = stock_qend['qdate'].ge(delist_date)

# 半年末对应本项目使用的半年报和年报
semiannual_end = stock_qend['qdate'].dt.month.isin([6, 12])
n_removed = (delisted_at_qend & semiannual_end).sum()
print(f'剔除期末已退市的股票 × 半年末：{n_removed:,} 组')

stock_qend = stock_qend.loc[~delisted_at_qend].copy()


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

# 统一报告期字段名称
fund_report = fund_report.rename(
    columns={'EndDate': 'rdate'}
)

# 筛选半年报、年报和季报
# fund_report = fund_report[
#     fund_report['ReportTypeID'].isin([1,2,3,4,5, 6])
# ].copy()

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

### 计算每个报告期的机构（基金管理公司）总数
# 统计的是报告样本中全部基金管理公司的数量，而不是持有某只股票的管理公司数量
# 作为最终哦功能是的分母
company_report['NumInst'] = (
    company_report.groupby('rdate')['FundCompanyID']
    .transform('nunique')
)


# ==============================================================================
# Step 3：提取基金持仓并匹配A股证券
# ==============================================================================

# Step 3.1：读取基金股票投资明细
# %%
data_dir = Path('/Volumes/苹果资料/mmm复现数据包/input/CSMAR')


compare_institution_holdings = True  # 是否用官方机构持股明细对账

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
# 限定基金持仓的样本时间范围
holdings = holdings.loc[
    holdings['rdate'].between(begdate, enddate)
].copy()
del holdings_list, data

# Step 3.2：匹配基金报告及管理公司信息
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

# Step 3.3：识别A股持仓并核验股票名称
# 构建A股股票匹配表
stock_map = (
    stock_qend[['Stkcd', 'qdate', 'Trddt', 'Clsprc']]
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
    names['Symbol'] = names['Symbol'].str.strip().str.zfill(6)# 代码统一为6位字符串
    names['ShortName'] = names['ShortName'].str.strip()
    name_parts.append(names.loc[names['ShortName'].fillna('').ne('')])

stock_names = (
    pd.concat(name_parts, ignore_index=True)
    .rename(columns={'Symbol': 'Stkcd', 'TradingDate': 'Trddt'})
    .drop_duplicates()
)
stock_map = stock_map.merge(
    stock_names,
    on=['Stkcd', 'Trddt'],
    how='left',
    validate='many_to_one',
)# 合并简称至stock_map

### 将基金持仓与 A 股股票表匹配（希望实现仅保留A股持仓）
holdings_check = holdings_v1.rename(columns={'Symbol': 'Stkcd'}).merge(
    stock_map, on=['Stkcd', 'rdate'], how='left', validate='many_to_one'
)

# 清洗股票名称并进行匹配
def clean_name(name):
    return (
        name.astype('string')
        .fillna('')
        .str.normalize('NFKC')
        .str.replace(r'\s+', '', regex=True)
        .str.casefold()
    )

# 分别清洗基金持仓名称和 A 股行情名称：
fund_name = clean_name(holdings_check['StockName'])
quote_name = clean_name(holdings_check['ShortName'])
has_quote = holdings_check['Trddt'].notna()# 股票代码和报告期是否成功匹配到 A 股行情
same_name = has_quote & fund_name.ne('') & fund_name.eq(quote_name)# 在成功匹配行情的基础上，股票名称是否一致。


# 仅对名称尚未匹配的 688 股票处理末尾 -U、-W。
check_suffix = has_quote & ~same_name & holdings_check['Stkcd'].str.fullmatch(
    r'688[0-9]{3}', na=False
)
fund_base = fund_name.loc[check_suffix].str.replace(r'-(?:u|w)$', '', regex=True)
quote_base = quote_name.loc[check_suffix].str.replace(r'-(?:u|w)$', '', regex=True)
suffix_rows = fund_base.index[fund_base.ne('') & fund_base.eq(quote_base)]
name_ok = same_name | holdings_check.index.isin(suffix_rows)


# 对已有沪深行情、但名称尚未通过的持仓，按「股票代码 × 曾用简称」补回。
alias_path = data_dir.parent.parent / (
    '中间结果/02_变量构造结果/股票名称/股票曾用名对照表.csv'
)
aliases = pd.read_csv(
    alias_path,
    usecols=['Stkcd', 'stkcd_name'],
    dtype={'Stkcd': 'string', 'stkcd_name': 'string'},
    encoding='utf-8-sig',
)

# 用与持仓名称相同的规则清洗曾用简称，再去掉空名称和重复键。
aliases['name_key'] = clean_name(aliases['stkcd_name'])
alias_keys = aliases.loc[
    aliases['name_key'].ne(''), ['Stkcd', 'name_key']
].drop_duplicates()

# 记录命中的原始持仓行号，不把字典合并到持仓明细。
alias_review = holdings_check.loc[
    has_quote & ~name_ok & fund_name.ne(''), ['Stkcd']
].copy()
alias_review['name_key'] = fund_name.loc[alias_review.index]

alias_hits = alias_review.reset_index(names='holding_row').merge(
    alias_keys,
    on=['Stkcd', 'name_key'],
    how='inner',
    validate='many_to_one',
)

name_ok = name_ok | holdings_check.index.isin(alias_hits['holding_row'])
print(f'曾用名字典补回：{len(alias_hits):,} 条')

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

# 从公司文件提取沪深 A 股的中文和英文全称
company_path = data_dir / '公司文件(1990-12-10至2026-08-21)' / 'TRD_Co.csv'
company = pd.read_csv(
    company_path,
    usecols=['Stkcd', 'Markettype', 'Conme', 'Conme_en'],
    dtype={'Stkcd': 'string'},
)
company = company.loc[company['Markettype'].isin(A_share)]

# 整理成「股票代码 × 清洗后的公司全称」，每个匹配键只保留一行
full_names = company.melt(
    id_vars='Stkcd',
    value_vars=['Conme', 'Conme_en'],
    value_name='full_name',
)
full_names['name_key'] = clean_name(full_names['full_name'])
full_name_keys = full_names.loc[
    full_names['name_key'].ne(''), ['Stkcd', 'name_key']
].drop_duplicates()

# 只核对已接上沪深行情、尚未通过名称校验的持仓
full_name_review = holdings_check.loc[
    has_quote & ~name_ok & ~is_foreign & fund_name.ne(''),
    ['Stkcd', 'Shares', 'MarketValue', 'Clsprc'],
].copy()
full_name_review['name_key'] = fund_name.loc[full_name_review.index]

full_name_hits = full_name_review.reset_index(names='holding_row').merge(
    full_name_keys,
    on=['Stkcd', 'name_key'],
    how='inner',
    validate='many_to_one',
)

# 用持股数和未复权收盘价复算市值，容许半分钱误差
value_from_price = full_name_hits['Shares'] * full_name_hits['Clsprc']
price_ok = (
    full_name_hits['Shares'].gt(0)
    & full_name_hits['Clsprc'].gt(0)
    & full_name_hits['MarketValue'].sub(value_from_price).abs().le(0.005)
)
restored_rows = full_name_hits.loc[price_ok, 'holding_row']
name_ok = name_ok | holdings_check.index.isin(restored_rows)

print(f'同代码、公司全称匹配：{len(full_name_hits):,} 条')
print(f'公司全称与价格均通过，补回：{len(restored_rows):,} 条')


# 得到最终的 A 股基金持仓表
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

# Step 3.4：与机构持股明细表交叉验证（可选）

# 读取机构持股明细表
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

                # 筛选可以用于对账的持仓记录
                detail = pd.read_csv(z.open(member), usecols=inst_cols, dtype=str)
                detail = detail.loc[
                    detail['Source'].isin(['1', '2', '3']) & detail['SystematicsID'].eq('P9401')
                ].copy()

                # 统一两张表的字段
                detail['FundID'] = detail['FundID'].str.strip().replace('', pd.NA)
                detail['FundID'] = detail['FundID'].fillna(
                    detail['ShareHolderID'].str.strip()
                )
                detail['rdate'] = pd.to_datetime(detail['EndDate'], errors='coerce')
                detail['Stkcd'] = detail['Symbol'].str.strip().str.zfill(6)
                detail['Shares'] = pd.to_numeric(detail['Holdshares'], errors='coerce')
                inst_parts.append(detail[['FundID', 'rdate', 'Stkcd', 'Shares']])# 转换后只保留四个字段

    if not inst_parts:
        raise FileNotFoundError(f'没有读取到机构持股明细：{inst_dir}')


    # 将两套数据限制在相同的样本范围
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
    # 仅保留持股数量大于 0 的记录
    institution_holdings = institution_holdings.loc[institution_holdings['Shares'].gt(0)]

    common_fund_dates = institution_holdings[fund_dates].drop_duplicates()
    main_compare = holdings_a.loc[holdings_a['Shares'].gt(0)].drop_duplicates().merge(
        common_fund_dates, on=fund_dates, how='inner', validate='many_to_one'
    )

    # 在股票层面汇总持仓
    by_stock_main = main_compare.groupby(stock_dates).agg(
        shares_main=('Shares', 'sum'),
        n_funds_main=('FundID', 'nunique'),
    )
    by_stock_inst = institution_holdings.groupby(stock_dates).agg(
        shares_inst=('Shares', 'sum'),
        n_funds_inst=('FundID', 'nunique'),
    )

    # 比较两套数据之间的差异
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

# %%
# ==============================================================================
# Step 4：统一持股数量口径并聚合至机构层面
# ==============================================================================

# Step 4.1：清理异常持仓

holdings_clean = holdings_a.loc[
    holdings_a['Shares'].gt(0)
    & holdings_a['FundCompanyID'].notna(),
    ['FundID', 'FundCompanyID', 'Stkcd', 'rdate', 'Shares']
].copy()

print(f'清洗前持仓记录数：{len(holdings_a):,}')
print(f'清洗后持仓记录数：{len(holdings_clean):,}')

# Step 4.2：使用报告期末实际持股数量
# IO使用与持仓同一时点、同一口径的实际股本
# HHI和Breadth无需进行股数复权


# Step 4.3：将基金持仓聚合至基金管理公司层面
# 首先在基金层面汇总：
fund_holdings = (
    holdings_clean
    .groupby(
        ['FundID', 'FundCompanyID', 'Stkcd', 'rdate'],
        as_index=False
    )
    .agg(Shares=('Shares', 'sum'))
)
# 再聚合至基金管理公司层面：
company_holdings = (
    fund_holdings
    .groupby(
        ['FundCompanyID', 'Stkcd', 'rdate'],
        as_index=False
    )
    .agg(
        Shares=('Shares', 'sum'),
        NumFunds=('FundID', 'nunique')
    )
)
# Step 4.4：构建 A 股持仓名单，并匹配两套相邻期进出标记

company_keys = ['FundCompanyID', 'rdate']

# 当期至少持有一只沪深 A 股的管理公司，每家公司每期计一次
company_ashare = (
    company_holdings[company_keys]
    .drop_duplicates()
    .sort_values(company_keys)
    .copy()
)

# 半年度编号，用来判断相邻两期是否都在持仓名单里
company_ashare['period'] = (
    company_ashare['rdate'].dt.year * 2
    + company_ashare['rdate'].dt.month.eq(12).astype(int)
)
period_by_company = company_ashare.groupby('FundCompanyID')['period']

company_ashare['first_ashare'] = (
    company_ashare['period'] - period_by_company.shift(1)
).ne(1)

company_ashare['last_ashare'] = (
    period_by_company.shift(-1) - company_ashare['period']
).ne(1)

# 公告口径沿用第 2 步的进出标记，持仓口径用上面新算的标记
holdings = company_holdings.merge(
    company_report[company_keys + ['first_report', 'last_report']],
    on=company_keys,
    how='left',
    validate='many_to_one',
).merge(
    company_ashare[company_keys + ['first_ashare', 'last_ashare']],
    on=company_keys,
    how='left',
    validate='many_to_one',
)

# %%
# Step 5.1：计算个股持股统计量和两套持股广度

holdings['shares_sq'] = holdings['Shares'] ** 2

io_metrics = holdings.groupby(['Stkcd', 'rdate'], as_index=False).agg(
    numowners=('FundCompanyID', 'nunique'),       # 持有该股的管理公司数
    newinst_report=('first_report', 'sum'),      # 持有该股且上期不在公告名单
    oldinst_report=('last_report', 'sum'),       # 持有该股且下期不在公告名单
    newinst_ashare=('first_ashare', 'sum'),       # 持有该股且上期不在持仓名单
    oldinst_ashare=('last_ashare', 'sum'),        # 持有该股且下期不在持仓名单
    io_total=('Shares', 'sum'),                  # 公募基金合计持股数
    io_ss=('shares_sq', 'sum'),                  # 管理公司持股数平方和
)

# 每个报告期分别计算两套分母
period_counts = pd.concat(
    [
        company_report.groupby('rdate')['FundCompanyID']
        .nunique().rename('numinst_report'),
        company_ashare.groupby('rdate')['FundCompanyID']
        .nunique().rename('numinst_ashare'),
    ],
    axis=1,
).reset_index()

# 只使用有 A 股持仓数据覆盖的报告期
period_counts = period_counts.loc[period_counts['numinst_ashare'].gt(0)]

# 用行情表补齐股票有行情、但当期没有观察到公募持仓的组合
stock_periods = (
    stock_qend[['Stkcd', 'qdate']]
    .rename(columns={'qdate': 'rdate'})
    .drop_duplicates()
    .merge(period_counts, on='rdate', how='inner', validate='many_to_one')
)

zero_cols = [
    'numowners', 'newinst_report', 'oldinst_report',
    'newinst_ashare', 'oldinst_ashare', 'io_total', 'io_ss',
]

io_metrics = (
    stock_periods.merge(
        io_metrics,
        on=['Stkcd', 'rdate'],
        how='left',
        validate='one_to_one',
    )
    .sort_values(['Stkcd', 'rdate'])
    .reset_index(drop=True)
)
# 标记该股票在当期未匹配到通过筛选的公募基金正持仓
io_metrics['io_missing'] = io_metrics['numowners'].isna()

# 为持股广度计算补齐零持仓
io_metrics[zero_cols] = io_metrics[zero_cols].fillna(0)

# 只有相邻两个半年末都在股票面板里，才计算广度变化
period = (
    io_metrics['rdate'].dt.year * 2
    + io_metrics['rdate'].dt.month.eq(12).astype(int)
)
consecutive = period.groupby(io_metrics['Stkcd']).diff().eq(1)

for suffix in ['ashare', 'report']:
    numinst = io_metrics[f'numinst_{suffix}']
    numowners = io_metrics['numowners']

    io_metrics[f'breadth_{suffix}'] = numowners / numinst

    # 两期都在该口径名单内的公司中，本期和上期各有多少家持有该股
    current_holders = numowners - io_metrics[f'newinst_{suffix}']
    previous_holders = (
        numowners - io_metrics[f'oldinst_{suffix}']
    ).groupby(io_metrics['Stkcd']).shift(1)

    # 用上一期该口径的全部管理公司数作分母
    previous_numinst = numinst.groupby(io_metrics['Stkcd']).shift(1)
    io_metrics[f'dbreadth_{suffix}'] = (
        (current_holders - previous_holders) / previous_numinst
    ).where(consecutive)

# Step 5.2：计算机构持股集中度（HHI）

io_metrics['ioc_hhi'] = (
    io_metrics['io_ss']
    / io_metrics['io_total'].pow(2)
).where(io_metrics['io_total'].gt(0))


# %%
### Step 6：匹配股票行情数据并计算机构持股比例（IOR）

# Step 6.1：反推A股总股本
stock_qend = stock_qend.copy()

stock_qend['tso'] = (
    stock_qend['total_size'] * 1e6
    / stock_qend['Clsprc']
).where(stock_qend['Clsprc'].gt(0))

# Step 6.2：匹配报告期末股票行情
io_ts = io_metrics.merge(
    stock_qend[
        ['Stkcd', 'qdate', 'Trddt',
         'Clsprc', 'tso', 'total_size']
    ].rename(columns={'qdate': 'rdate'}),
    on=['Stkcd', 'rdate'],
    how='left',
    validate='one_to_one'
).sort_values(['Stkcd', 'rdate'])

# Step 6.3：保留有效总股本的记录
io_ts = io_ts.loc[io_ts['tso'].gt(0)].copy()

# 计算公募基金持股比例
io_ts['ior'] = io_ts['io_total'] / io_ts['tso']

# 标记持股比例超过100%的异常记录
io_ts['io_g1'] = io_ts['ior'].gt(1).astype(int)

# %%
# Step 7：基金管理公司持股指标的描述性统计与结果展示
# 机构识别单位：基金管理公司（FundCompanyID）
# 持仓定义：同一基金管理公司旗下公募基金持仓的加总

# Step 7.1：检查重复记录并排序
assert not io_ts.duplicated(['rdate', 'Stkcd']).any()

io_ts = io_ts.sort_values(
    ['rdate', 'Stkcd']
).reset_index(drop=True)


# Step 7.2：计算每个报告期的横截面统计量
io_stats = (
    io_ts.groupby('rdate', as_index=False)
    .agg(
        # 样本数量
        ncomps=('ior', 'count'),
        ncomps_noholding=('io_missing', 'sum'),
        sum_io_g1=('io_g1', 'sum'),

        # 基金管理公司持股比例和集中度中位数
        ior=('ior', 'median'),
        ioc_hhi=('ioc_hhi', 'median'),

        # 两套持股广度中位数
        breadth_report=('breadth_report', 'median'),
        breadth_ashare=('breadth_ashare', 'median'),

        # 两套持股广度变化中位数
        dbreadth_report=('dbreadth_report', 'median'),
        dbreadth_ashare=('dbreadth_ashare', 'median'),
    )
)


# Step 7.3：计算数据覆盖与异常值比例
io_stats['io_missing'] = (
    io_stats['ncomps_noholding'] / io_stats['ncomps']
)

io_stats['io_g1'] = (
    io_stats['sum_io_g1'] / io_stats['ncomps']
)

io_stats = io_stats.drop(columns=['sum_io_g1'])


# Step 7.4：基金管理公司持股统计指标的时间序列
# 持股比例、持股集中度、持仓未匹配比例及异常持股比例

STATS = [
    ('ior', '持股比例中位数（IOR）', '#2a78d6'),
    ('io_missing', '未观察到机构持仓的股票占比（IO Missing）', '#eb6834'),
    ('ioc_hhi', '持股集中度中位数（HHI）', '#1baf7a'),
    ('io_g1', '机构持股比例超过100%的股票占比（IOR > 1）', '#eda100'),
]

fig = go.Figure()

for col, label, color in STATS:
    fig.add_trace(
        go.Scatter(
            x=io_stats['rdate'],
            y=io_stats[col],
            name=label,
            mode='lines',
            line=dict(color=color, width=2),
            hovertemplate=label + '：%{y:.3f}<extra></extra>',
        )
    )

fig.update_layout(
    title=dict(
        text='中国A股基金管理公司持股统计指标（IO Statistics）'
        '<br><sup>'
        f'{io_stats.rdate.min():%Y年%m月}–{io_stats.rdate.max():%Y年%m月}'
        ' | 持仓为旗下公募基金持仓加总'
        '</sup>',
        x=0,
        xanchor='left',
    ),
    template='plotly_white',
    height=560,
    margin=dict(l=70, r=40, t=90, b=150),
    font=dict(
        family='PingFang SC, Arial, sans-serif',
        size=13
    ),
    hovermode='x unified',
    legend=dict(
        orientation='h',
        x=0,
        y=-0.18,
        yanchor='top'
    ),
    xaxis=dict(
        title='报告期末（Report Date）',
        showgrid=False,
        range=[
            io_stats.rdate.min(),
            io_stats.rdate.max()
        ],
    ),
    yaxis=dict(
        title='指标数值',
        gridcolor='#ecebe7',
        zeroline=False
    ),
)

fig.show()


# Step 7.5：基金管理公司持股广度（Breadth）中位数对比
# 公告机构口径 vs A股持仓机构口径

fig_breadth = go.Figure()

for col, label, color in [
    ('breadth_report', '公告机构口径（Breadth）', '#2a78d6'),
    ('breadth_ashare', 'A股持仓机构口径（Breadth）', '#eb6834'),
]:
    fig_breadth.add_trace(
        go.Scatter(
            x=io_stats['rdate'],
            y=io_stats[col],
            name=label,
            mode='lines',
            line=dict(color=color, width=2),
            hovertemplate=label + '：%{y:.2%}<extra></extra>',
        )
    )

fig_breadth.update_layout(
    title=dict(
        text='中国A股基金管理公司持股广度中位数（Breadth）'
        '<br><sup>公告机构口径 vs A股持仓机构口径</sup>',
        x=0,
        xanchor='left',
    ),
    template='plotly_white',
    font=dict(
        family='PingFang SC, Arial, sans-serif',
        size=13
    ),
    hovermode='x unified',
    xaxis_title='报告期末（Report Date）',
    yaxis=dict(
        title='持股广度（Breadth）',
        tickformat='.1%'
    ),
)

fig_breadth.show()


# Step 7.6：基金管理公司持股广度变化（DBreadth）中位数对比
# 公告机构口径 vs A股持仓机构口径

fig_dbreadth = go.Figure()

for col, label, color in [
    ('dbreadth_report', '公告机构口径（DBreadth）', '#2a78d6'),
    ('dbreadth_ashare', 'A股持仓机构口径（DBreadth）', '#eb6834'),
]:
    fig_dbreadth.add_trace(
        go.Scatter(
            x=io_stats['rdate'],
            y=io_stats[col],
            name=label,
            mode='lines',
            line=dict(color=color, width=2),
            hovertemplate=label + '：%{y:.2%}<extra></extra>',
        )
    )

fig_dbreadth.update_layout(
    title=dict(
        text='中国A股基金管理公司持股广度变化中位数（DBreadth）'
        '<br><sup>公告机构口径 vs A股持仓机构口径</sup>',
        x=0,
        xanchor='left',
    ),
    template='plotly_white',
    font=dict(
        family='PingFang SC, Arial, sans-serif',
        size=13
    ),
    hovermode='x unified',
    xaxis_title='报告期末（Report Date）',
    yaxis=dict(
        title='持股广度变化（DBreadth）',
        tickformat='.1%'
    ),
)

fig_dbreadth.add_hline(y=0, line_dash='dash')

fig_dbreadth.show()


# %%
# Step 8：不同市值组的基金管理公司持股比例（IOR）

io_bucket = io_ts.copy()

# Step 8.1：每个半年度报告期按股票总市值划分五组

io_bucket = io_bucket.loc[
    io_bucket['total_size'].gt(0)
].copy()# 额外要求总市值大于0，同时排除了市值缺失的股票

io_bucket['bucket'] = (
    io_bucket.groupby('rdate')['total_size']
    .transform(lambda x: pd.qcut(x, 5, labels=False))
    + 1
)

# Step 8.2：将持股比例上限设为100%（但是我们其实之前已经检查过没有超过100%，所以这步执行后不会有任何变化）
io_bucket['ior'] = io_bucket['ior'].clip(upper=1)

# Step 8.3：计算每个报告期各市值组的等权平均持股比例

io_bucket_mean = (
    io_bucket.groupby(['rdate', 'bucket'])['ior']
    .mean()
    .reset_index()
)


# Step 8.4：将市值分组持股比例转换为宽表

io_bucket_ts = io_bucket_mean.pivot(
    index='rdate',
    columns='bucket',
    values='ior'
).reset_index()

io_bucket_ts = io_bucket_ts.rename(
    columns={
        1: 'IOR 1 Small',
        2: 'IOR 2',
        3: 'IOR 3',
        4: 'IOR 4',
        5: 'IOR 5 Large',
    }
)


# Step 8.5：不同市值组的基金管理公司平均持股比例（IOR）

QUINTS = [
    ('IOR 1 Small', 'Q1：小市值组', '#86b6ef'),
    ('IOR 2', 'Q2：较小市值组', '#5598e7'),
    ('IOR 3', 'Q3：中等市值组', '#2a78d6'),
    ('IOR 4', 'Q4：较大市值组', '#1c5cab'),
    ('IOR 5 Large', 'Q5：大市值组', '#104281'),
]

# 提取各组最后一期的有效IOR
ends = {
    col: io_bucket_ts[col].dropna().iloc[-1]
    for col, _, _ in QUINTS
}

# 调整末端标签的位置，避免文字重叠
shift = {col: 0 for col in ends}

order = sorted(ends, key=ends.get)

for lo, hi in zip(order, order[1:]):
    if ends[hi] - ends[lo] < 0.005:
        shift[lo] -= 12
        shift[hi] += 12

# 创建画布
fig_size = go.Figure()

for col, label, color in QUINTS:

    # 绘制各市值组的持股比例时间序列
    fig_size.add_trace(
        go.Scatter(
            x=io_bucket_ts['rdate'],
            y=io_bucket_ts[col],
            name=label,
            mode='lines',
            line=dict(color=color, width=2),
            hovertemplate=label + '：%{y:.2%}<extra></extra>',
        )
    )

    # 添加折线末端的数值标签
    fig_size.add_annotation(
        x=io_bucket_ts.loc[
            io_bucket_ts[col].notna(), 'rdate'
        ].iloc[-1],
        y=ends[col],
        text=f'<b>Q{col.split()[1]}</b> {ends[col]:.2%}',
        showarrow=False,
        xanchor='left',
        xshift=8,
        yshift=shift[col],
        font=dict(size=12, color='#0b0b0b'),
    )

# 设置图形格式
fig_size.update_layout(
    title=dict(
        text='中国A股不同市值组的基金管理公司平均持股比例（IOR）'
        '<br><sup>'
        '每个报告期按总市值五分组，组内等权平均 | '
        f'{io_bucket_ts.rdate.min():%Y年%m月}–'
        f'{io_bucket_ts.rdate.max():%Y年%m月}'
        '</sup>',
        x=0,
        xanchor='left',
    ),
    template='plotly_white',
    height=560,
    margin=dict(l=70, r=110, t=90, b=150),
    font=dict(
        family='PingFang SC, Arial, sans-serif',
        size=13,
        color='#0b0b0b'
    ),
    paper_bgcolor='#fcfcfb',
    plot_bgcolor='#fcfcfb',
    hovermode='x unified',
    legend=dict(
        orientation='h',
        x=0,
        y=-0.18,
        yanchor='top'
    ),
    xaxis=dict(
        title='报告期末（Report Date）',
        showgrid=False,
        ticks='outside',
        tickcolor='#c3c2b7',
        linecolor='#c3c2b7',
        range=[
            io_bucket_ts.rdate.min(),
            io_bucket_ts.rdate.max()
        ],
    ),
    yaxis=dict(
        title='平均持股比例（IOR）',
        tickformat='.0%',
        gridcolor='#ecebe7',
        zeroline=False
    ),
)

# 调整横坐标标题和图例的位置
fig_size.update_layout(
    height=650,
    margin=dict(l=70, r=120, t=90, b=170),
    legend=dict(
        orientation='h',
        x=0,
        y=-0.28,
        yanchor='top'
    ),
    xaxis=dict(
        title_standoff=15
    )
)

fig_size.show()
# %%
