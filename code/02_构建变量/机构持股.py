# %%
import pandas as pd
import numpy as np
import datetime as dt
from pandas.tseries.offsets import * # 导入 Pandas 中的日期偏移工具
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
# 读取数据
daily = pd.read_csv(path, parse_dates=['Trddt'], dtype={'Stkcd': str}) # 读取 CSV 文件，并将 'TRADE_DT' 列解析为日期格式
print('成功读取 CSMAR 日个股回报率数据，数据量为：', daily.shape) # 输出读取成功的信息和数据的形状

# 清洗数据，时间范围、市场范围、股票代码标准化
daily = daily[(daily['Trddt'] >= begdate) & (daily['Trddt'] <= enddate)] # 筛选指定日期范围内的数据
daily = daily[daily['Markettype'].isin(A_share)] # 筛选指定市场类型的数据
daily['Stkcd'] = daily['Stkcd'].astype(str).str.zfill(6)

# %%
### 计算一系列变量
# 计算月末日期和季末日期
daily['mdate'] = daily['Trddt'] + pd.offsets.MonthEnd(0) 
daily['qdate'] = daily['Trddt'] + pd.offsets.QuarterEnd(0)


# 计算调整后的价格、总股本和市值

# %%
### 转换为月度数据了

# 排除节假日填充记录
monthly = daily.loc[daily['Filling'].isin([0, 1])]

# 提取每只股票每个月最后一条行情
monthly = (
    monthly.sort_values(['Stkcd', 'Trddt'])
    .drop_duplicates(['Stkcd', 'mdate'], keep='last')
    .reset_index(drop=True)
)



# %%

# A股总市值（百万元）
monthly['total_size'] = monthly['Dsmvtll'] / 1000

# 保留必要字段
monthly = monthly[
    ['Stkcd', 'mdate', 'qdate', 'Trddt', 'Clsprc' , 'total_size']
].copy()
# %%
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

# %%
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
# %%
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

# %%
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

# %%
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

# %%
# 构建管理公司层面的报告记录
company_report = (
    fst_vint[['FundCompanyID', 'rdate']]
    .drop_duplicates()
    .sort_values(['FundCompanyID', 'rdate'])
    .reset_index(drop=True)
)
# %%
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
# %%
# 计算每个报告期的机构总数
company_report['NumInst'] = (
    company_report.groupby('rdate')['FundCompanyID']
    .transform('nunique')
)




# %%
from pathlib import Path

holdings_dir = Path(
    '/Volumes/苹果资料/mmm复现数据包/input/CSMAR/公募基金'
)

zip_paths = sorted(
    holdings_dir.glob('股票投资明细表*/*.zip')
)

print(len(zip_paths))

holdings_list = []

for path in zip_paths:
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if (
                Path(name).name.startswith('Fund_Portfolio_Stock')
                and name.endswith('.csv')
            ):
                data = pd.read_csv(
                    z.open(name),
                    usecols=[
                        'FundID',# 基金编号
                        'ReportTypeID',# 定期报告类型
                        'EndDate',# 持仓报告期末日期
                        'Symbol',# 持有的股票代码
                        'StockName',  # 基金报告披露的证券名称
                        'Shares',# 持股数量
                        'InvestmentType',# [投资类型分类] - 1=积极投资； 2=指数投资；3=综合；4=新股型。
                        'MarketValue'# 持股市值
                    ],
                    dtype={
                        'FundID': str,
                        'Symbol': str
                    },
                    parse_dates=['EndDate']
                )

                # 只保留半年报和年报
                data = data[data['ReportTypeID'].isin([5, 6])]

                holdings_list.append(data)

    print(f'已读取：{path.name}')

holdings = pd.concat(holdings_list, ignore_index=True)

del holdings_list, data


# %%
# 统一报告期字段名称
holdings = holdings.rename(columns={'EndDate': 'rdate'})

# 匹配基金持仓对应的管理公司及公告日期
holdings_v1 = holdings.merge(
    fst_vint[
        ['FundID', 'rdate', 'ReportTypeID',
         'FundCompanyID', 'DeclareDate']
    ],
    how='left',
    on=['FundID', 'rdate', 'ReportTypeID'],
    validate='many_to_one',
    indicator=True
)

# 保留未匹配记录，便于后续核查
unmatched = holdings_v1.loc[
    holdings_v1['_merge'] == 'left_only'
].copy()

# 保留成功匹配的持仓记录
holdings_v1 = (
    holdings_v1[holdings_v1['_merge'] == 'both']
    .drop(columns='_merge')
    .reset_index(drop=True)
)
# %%
# 沪深 A 股候选：每只股票每个报告期对应一条实际行情日
stock_map = (
    stock_qend[['Stkcd', 'qdate', 'Trddt']]
    .rename(columns={'qdate': 'rdate'})
    .drop_duplicates()
)

# 历史简称表较大，分块读取，每块只留需要的行情日
name_path = (
    '/Volumes/苹果资料/mmm复现数据包/中间结果/00_合并原始数据/'
    'CSMAR_股票历史日行情信息表_前复权_1996_2025_合并结果.csv'
)
quote_dates = stock_map['Trddt'].unique()  # 需要查简称的实际行情日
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
    names = names.loc[names['ShortName'].fillna('').ne('')]
    name_parts.append(names)

# 同一代码、同一天若有多个不同简称，留待核查
stock_names = (
    pd.concat(name_parts, ignore_index=True)
    .rename(columns={'Symbol': 'Stkcd', 'TradingDate': 'Trddt'})
    .drop_duplicates()
    .drop_duplicates(subset=['Stkcd', 'Trddt'], keep=False)
)
stock_map = stock_map.merge(
    stock_names,
    how='left',
    on=['Stkcd', 'Trddt'],
    validate='many_to_one',
)

# 先找沪深 A 股候选，再核对基金名称和历史简称
holdings_check = holdings_v1.rename(columns={'Symbol': 'Stkcd'}).merge(
    stock_map,
    how='left',
    on=['Stkcd', 'rdate'],
    validate='many_to_one',
)

def clean_name(name):
    """统一全半角、空白和英文字母大小写，保留原始名称列。"""
    return (
        name.astype('string')
        .fillna('')
        .str.normalize('NFKC')
        .str.replace(r'\s+', '', regex=True)
        .str.casefold()
    )

fund_name = clean_name(holdings_check['StockName'])
quote_name = clean_name(holdings_check['ShortName'])
has_quote = holdings_check['Trddt'].notna()  # 有沪深 A 股行情候选
same_name = has_quote & fund_name.ne('') & fund_name.eq(quote_name)

holdings_v2 = holdings_check.loc[same_name].reset_index(drop=True)
holdings_name_review = holdings_check.loc[has_quote & ~same_name].copy()
holdings_no_quote = holdings_check.loc[~has_quote].copy()

print('名称一致的持仓行数：', len(holdings_v2))
print('有行情候选、名称待核查的行数：', len(holdings_name_review))
print('无行情候选的行数：', len(holdings_no_quote))


# %%
# 统一基金披露名和历史行情简称，只去掉末尾的标识
suffix = r'-(?:u|w)$'  # clean_name 已经把英文字母转成小写
fund_base = clean_name(holdings_name_review['StockName']).str.replace(
    suffix, '', regex=True
)
quote_base = clean_name(holdings_name_review['ShortName']).str.replace(
    suffix, '', regex=True
)

# 只补回 688 开头、去掉标识后名称完全一致的持仓
is_688 = holdings_name_review['Stkcd'].str.fullmatch(r'688\d{3}', na=False)
restore = is_688 & fund_base.ne('') & fund_base.eq(quote_base)

holdings_v2_next = pd.concat(
    [holdings_v2, holdings_name_review.loc[restore]],
    ignore_index=True,
)
review_left = holdings_name_review.loc[~restore].copy()

print('本轮补回的持仓行数', int(restore.sum()))
print('剩余待核查行数', len(review_left))

# 剩余组合按出现次数排序，同时查看涉及的报告期
review_left.groupby(
    ['Stkcd', 'StockName', 'ShortName'], dropna=False
).agg(
    行数=('rdate', 'size'),
    最早报告期=('rdate', 'min'),
    最晚报告期=('rdate', 'max'),
).sort_values('行数', ascending=False).head(20)

# %%
# 已核实属于同一证券的名称组合
known_names = pd.DataFrame(
    [
        ['001369', '双欣材料', '双欣环保'],
        ['000975', '山金国际', '银泰黄金'],
        ['601717', '中创智领', '郑煤机'],
        ['002601', '龙佰集团', '龙蟒佰利'],
    ],
    columns=['Stkcd', 'StockName', 'ShortName'],
)
known_names['name_ok'] = True  # 是否属于已核实的名称组合

# 给剩余待核查持仓匹配上述对应关系
rename_check = review_left.merge(
    known_names,
    how='left',
    on=['Stkcd', 'StockName', 'ShortName'],
    validate='many_to_one',
)

restore_name = rename_check.pop('name_ok').eq(True)  # 本轮补回标记

# 在上轮结果基础上继续补回
holdings_v2_more = pd.concat(
    [holdings_v2_next, rename_check.loc[restore_name]],
    ignore_index=True,
)
review_left_more = rename_check.loc[~restore_name].copy()

print('本轮补回行数', int(restore_name.sum()))
print('累计保留行数', len(holdings_v2_more))
print('剩余待核查行数', len(review_left_more))
# %%
