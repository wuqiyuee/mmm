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
            'FundID',
            'MasterFundCode',
            'FullName',
            'FundCompanyID',
            'FundCompanyName',
            'InceptionDate',
            'CategoryID',
            'Fundstatus',
            'IsIndexFund'
        ],
        dtype=str
    )

fund_info.head()