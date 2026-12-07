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

# Step 4.1：检查重复持仓及异常记录

# Step 4.2：统一持股数量口径

# Step 4.3：将基金持仓聚合至基金管理公司层面

# Step 4.4：匹配机构报告连续性及机构总数
# %%
