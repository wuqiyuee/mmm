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



# %%
# 按照上市公司基本信息变更表 生成一张日度股票名称表

import pandas as pd
import csv 
import re

# 第四列是变更属性，只读取“证券简称”记录
short_name_record = re.compile(r'^"\d{6}","[^"]*","[^"]*","证券简称",')

change_path = '/Volumes/苹果资料/mmm复现数据包/input/CSMAR/上市公司基本信息变更表（1990-12-10至2026-12-31)/STK_LISTEDCOINFOCHG.csv'

with open(change_path, encoding='utf-8-sig', newline='') as f:
    columns = next(csv.reader([next(f)]))
    rows = [
        next(csv.reader([line], strict=True))
        for line in f
        if short_name_record.match(line)
    ]

assert all(len(row) == len(columns) for row in rows), '证券简称记录的列数与表头不一致'

change_df = pd.DataFrame(rows, columns=columns)

change_df = change_df[['Symbol', 'ImplementDate','Value_Before','Value_After']]

change_df = change_df.rename(columns={
                'Symbol': 'Stkcd',
                'ImplementDate': 'change_date',
                'Value_Before': 'old_name',
                'Value_After': 'new_name'
            })

change_df = change_df.sort_values(['Stkcd', 'change_date']).reset_index(drop=True)
# %%
# 简称变更记录，股票代码保留前导零
name_events = pd.DataFrame({
    'Stkcd': change_df['Stkcd'].astype('string'),
    'change_date': pd.to_datetime(change_df['change_date'], format='%Y-%m-%d'),
    'stock_name': change_df['new_name'],
})
assert not name_events.duplicated(['Stkcd', 'change_date']).any(), '同一股票同日有多条变更'

daily_path = (
    '/Volumes/苹果资料/mmm复现数据包/中间结果/01_清洗后样本/'
    '完整个股交易日面板索引_td.csv'
)
stock_days = pd.read_csv(
    daily_path,
    usecols=['Stkcd', 'Trddt'],
    dtype={'Stkcd': 'string'},
    parse_dates=['Trddt'],
    date_format='%Y-%m-%d',
)

# 两张表都按日期排序，再在同一股票内匹配最近一次已实施的变更
daily_name = pd.merge_asof(
    stock_days.sort_values('Trddt'),
    name_events.sort_values('change_date'),
    by='Stkcd',
    left_on='Trddt',
    right_on='change_date',
    direction='backward',
    allow_exact_matches=True,
).drop(columns='change_date')

# %%
# 只保留已经实施的简称
stkcd_names = change_df.melt(
                    id_vars='Stkcd',
                    value_vars=['new_name', 'old_name'],
                    value_name='stkcd_name',)

stkcd_names = stkcd_names.loc[
    stkcd_names['stkcd_name'].fillna('').str.strip().ne(''),
    ['Stkcd', 'stkcd_name'],
].drop_duplicates(ignore_index=True)


# %%
# 用统一格式生成「股票代码 → 历年简称集合」
aliases = stkcd_names.assign(
    name_key=clean_name(stkcd_names['stkcd_name'])
)
names_by_code = (
    aliases.loc[aliases['name_key'].ne('')]
    .groupby('Stkcd')['name_key']
    .agg(set)
    .to_dict()
)

# 标记基金披露名是否为同代码曾用过的简称
name_review = review_left_daily.copy()
fund_name_key = clean_name(name_review['StockName'])

name_review['known_name'] = [
    name in names_by_code.get(code, ())
    for code, name in zip(name_review['Stkcd'], fund_name_key)
]

print('命中同代码历史简称的行数', name_review['known_name'].sum())
# %%
# 从同一张变更表中读取「公司全称」记录
full_name_record = re.compile(r'^"\d{6}","[^"]*","[^"]*","公司全称",')
with open(change_path, encoding='utf-8-sig', newline='') as f:
    header = next(csv.reader([next(f)]))
    full_name_rows = [
        next(csv.reader([line], strict=True))
        for line in f
        if full_name_record.match(line)
    ]

full_names = pd.DataFrame(full_name_rows, columns=header)[
    ['Symbol', 'SecurityID', 'ImplementDate', 'Value_After']
].rename(columns={
    'Symbol': 'Stkcd',
    'ImplementDate': 'valid_from',
    'Value_After': 'full_name',
})

# 全称自实施日起生效，到下一次全称变更日为止
full_names['valid_from'] = pd.to_datetime(full_names['valid_from'])
full_names = full_names.sort_values(['Stkcd', 'SecurityID', 'valid_from'])
full_names['valid_to'] = full_names.groupby(
    ['Stkcd', 'SecurityID']
)['valid_from'].shift(-1)
full_names['full_name_key'] = clean_name(full_names['full_name'])

# 只取简称未命中的持仓。行号用于把核对结果标回原行
full_name_review = name_review.loc[~name_review['known_name']].reset_index(drop=True)
full_name_review['holding_row'] = full_name_review.index
full_name_review['fund_name_key'] = clean_name(full_name_review['StockName'])
full_name_review['window_end'] = full_name_review['DeclareDate'].where(
    full_name_review['DeclareDate'].ge(full_name_review['rdate']),
    full_name_review['rdate'],
)

pairs = full_name_review[
    ['holding_row', 'Stkcd', 'fund_name_key', 'rdate', 'window_end']
].merge(full_names, on='Stkcd', how='inner')

# 全称有效期须与报告期末至公告日的窗口重叠
valid = pairs['valid_from'].le(pairs['window_end']) & (
    pairs['valid_to'].isna() | pairs['rdate'].lt(pairs['valid_to'])
)
fund_key = pairs['fund_name_key']
exact = valid & fund_key.ne('') & fund_key.eq(pairs['full_name_key'])

# 去掉全称末尾的公司后缀及紧邻的括号内容，只用于找候选
name_stem = pairs['full_name_key'].str.replace(
    r'(?:\([^()]+\))?(?:股份有限公司|有限责任公司|有限公司)$',
    '',
    regex=True,
)
shortened = valid & ~exact & fund_key.ne('') & fund_key.eq(name_stem)

full_name_review['full_name_ok'] = full_name_review['holding_row'].isin(
    pairs.loc[exact, 'holding_row']
)
full_name_review['short_name_candidate'] = (
    ~full_name_review['full_name_ok']
    & full_name_review['holding_row'].isin(pairs.loc[shortened, 'holding_row'])
)

print('全称精确命中', full_name_review['full_name_ok'].sum())
print('省略全称尾部的候选', full_name_review['short_name_candidate'].sum())

# %%
import pandas as pd
from pathlib import Path
from zipfile import ZipFile

# ============================================================
# 1. 定位数据文件夹
# ============================================================

# 自动寻找项目根目录（要求项目中存在 input/CSMAR）
current_path = Path(__file__).resolve()

PROJECT_ROOT = next(
    (
        p for p in current_path.parents
        if (p / "input" / "CSMAR").is_dir()
    ),
    None
)

if PROJECT_ROOT is None:
    raise FileNotFoundError("未找到项目根目录，请检查文件路径。")

DATA_DIR = (
    PROJECT_ROOT
    / "input"
    / "CSMAR"
    / "公司研究系列-机构投资者"
    / "机构持股明细表"
)

print("数据文件夹：", DATA_DIR)


# ============================================================
# 2. 获取所有 ZIP 文件
# ============================================================

zip_files = sorted(DATA_DIR.glob("*.zip"))

print(f"\n共找到 {len(zip_files)} 个压缩包：")

for file in zip_files:
    print(file.name)


# ============================================================
# 3. 定义读取 ZIP 内部 CSV 的函数
# ============================================================

def read_csv_from_zip(zip_file, csv_name):

    encodings = ["utf-8-sig", "gb18030", "gbk"]

    last_error = None

    for encoding in encodings:

        try:
            with ZipFile(zip_file, "r") as zf:
                with zf.open(csv_name) as f:

                    df = pd.read_csv(
                        f,
                        encoding=encoding,
                        low_memory=False
                    )

            print(
                f"读取成功：{csv_name} | "
                f"编码：{encoding} | "
                f"行数：{len(df):,}"
            )

            return df

        except UnicodeDecodeError as e:
            last_error = e

    raise last_error


# ============================================================
# 4. 遍历所有压缩包，读取内部 CSV
# ============================================================

data_list = []

for zip_file in zip_files:

    print(f"\n正在处理：{zip_file.name}")

    with ZipFile(zip_file, "r") as zf:

        # 获取压缩包内所有 CSV 文件
        csv_files = sorted([
            name for name in zf.namelist()
            if name.lower().endswith(".csv")
            and not name.startswith("__MACOSX/")
        ])

    if not csv_files:
        print("该压缩包没有找到 CSV 文件。")
        continue

    for csv_name in csv_files:

        df = read_csv_from_zip(zip_file, csv_name)

        # 保留数据来源
        df["source_zip"] = zip_file.name
        df["source_csv"] = csv_name

        data_list.append(df)


# ============================================================
# 5. 合并所有 CSV
# ============================================================

if not data_list:
    raise ValueError("没有成功读取任何 CSV 文件。")

institution_holdings = pd.concat(
    data_list,
    ignore_index=True,
    sort=False
)


# ============================================================
# 6. 查看读取结果
# ============================================================

print("\n" + "=" * 60)

print("机构持股明细数据读取完成！")

print("数据维度：", institution_holdings.shape)

print("\n字段名称：")
print(institution_holdings.columns.tolist())

print("\n前五行数据：")
print(institution_holdings.head())

print("\n数据类型：")
print(institution_holdings.dtypes)
