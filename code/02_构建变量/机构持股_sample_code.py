##################################################
# Calculate IO, Concentration and Breadth Ratios #
# Qingyi (Freda) Song Drechsler                  #
# Date: November 2018                            #
# Updated: June 2020                             #
# Updated: October 2026, CRSP CIZ format         #
##################################################

import pandas as pd
import numpy as np
import wrds
import datetime as dt
from pandas.tseries.offsets import *
import plotly.graph_objects as go
import plotly.io as pio

pio.renderers.default = 'notebook_connected'

###################
# Connect to WRDS #
###################
conn = wrds.Connection()

######################################
# Step 1                             #
# CRSP Block                         #
######################################

# set sample date range
begdate = '03/01/1980'
# 13F report dates through December 2025: on WRDS, Q1 2026 lacks
# Vanguard's holdings (filing header only), which would understate
# ownership. CRSP uses the same end date: Step 6 keeps stocks
# without 13F data through a right join.
enddate = '12/31/2025'

# sql similar to crspmerge macro

# CRSP CIZ format: msf_v2 carries the security attributes on each record;
# common stocks only (equivalent to legacy shrcd = 10 or 11)
crsp_m = conn.raw_sql(
    f"""
    select distinct permno, mthcaldt, mthret, mthvol, shrout, mthprc,
           mthcumfacpr, mthcumfacshr
    from crsp_m_stock.msf_v2
    where mthcaldt between '{begdate}' and '{enddate}'
    and sharetype='NS' and securitytype='EQTY' and securitysubtype='COM'
    and usincflg='Y' and issuertype in ('ACOR', 'CORP')
    """,
    date_cols=['mthcaldt'],
)

# change variable format to int
crsp_m[['permno']] = crsp_m[['permno']].astype(int)

# get month and quarter-end dates
crsp_m['mdate'] = crsp_m['mthcaldt'] + pd.offsets.MonthEnd(0)
crsp_m['qdate'] = crsp_m['mthcaldt'] + pd.offsets.QuarterEnd(0)

# calculate adjusted price, total shares and market cap
crsp_m['p'] = (
    crsp_m['mthprc'].abs() / crsp_m['mthcumfacpr']
)  # price adjusted
crsp_m['tso'] = (
    crsp_m['shrout'] * crsp_m['mthcumfacshr'] * 1e3
)  # total shares out adjusted
crsp_m['me'] = crsp_m['p'] * crsp_m['tso'] / 1e6  # market cap in $mil

# keep only relevant columns
crsp_m = crsp_m[
    [
        'permno',
        'mdate',
        'qdate',
        'mthcaldt',
        'mthcumfacshr',
        'p',
        'tso',
        'me',
    ]
]

# For each stock(permno), each quarter (qdate),
# find the last monthly date (mdate)
qend = (
    crsp_m[['permno', 'mdate', 'qdate']]
    .groupby(['permno', 'qdate'])['mdate']
    .max()
    .reset_index()
)# 在每只股票、每个季度内寻找最后一个有数据的月份

# Merge back to keep last monthly observation for each quarter
crsp_qend = pd.merge(
    crsp_m, qend, how='inner', on=['permno', 'qdate', 'mdate']
)# 取该季度内最后一个可用月份

######################################
# Step 2                             #
# Merge TR 13f s34type1 and s34type3 #
######################################

fst_vint = conn.raw_sql(
    """
    select rdate, fdate, mgrno, mgrname 
    from tfn.s34type1
    """,
    date_cols=['rdate', 'fdate'],
)# rdate 持仓报告期末日期、 fdate 持仓报告发布日期、mgrno 机构管理者唯一编号、mgrname 机构管理者名称

# Keep first vintage with holding data for each mgrno-rdate combo
min_fdate = (
    fst_vint.groupby(['mgrno', 'rdate'])['fdate'].min().reset_index()
)# 保留最早的版本

# Merge back with the fst_vint data to keep only the first vintage records
fst_vint = pd.merge(
    fst_vint, min_fdate, how='inner', on=['mgrno', 'rdate', 'fdate']
)

# Sort by mgrno and rdate and create lag_rdate to calculate gap
# 按照机构编号和报告日期排序，然后在每家机构内部，通过 shift(1) 获取上一条报告记录的日期。
fst_vint = fst_vint.sort_values(['mgrno', 'rdate'])
fst_vint['lag_rdate'] = fst_vint.groupby(['mgrno'])['rdate'].shift(1)

# Number of quarters gap between rdate and lag_rdate
# 计算报告间隔
fst_vint['rdate_year'] = fst_vint.rdate.dt.year
fst_vint['rdate_qtr'] = fst_vint.rdate.dt.quarter

fst_vint['lag_rdate_year'] = fst_vint.lag_rdate.dt.year
fst_vint['lag_rdate_qtr'] = fst_vint.lag_rdate.dt.quarter

fst_vint['qtr'] = (fst_vint.rdate_year - fst_vint.lag_rdate_year) * 4 + (
    fst_vint.rdate_qtr - fst_vint.lag_rdate_qtr
)# 计算当前报告和上一条报告之间相隔几个季度


# label first_report flag 标记首次报告
fst_vint['first_report'] = (fst_vint.qtr.isnull()) | (fst_vint.qtr >= 2)
fst_vint = fst_vint.drop(['qtr'], axis=1)

# Last report by manager or missing 13F reports in the next quarter(s)
fst_vint = fst_vint.sort_values(
    ['mgrno', 'rdate'], ascending=[True, False]
)
fst_vint['lead_rdate'] = fst_vint.groupby(['mgrno'])['rdate'].shift(1)

# Number of quarters gap between lead_rdate and rdate
fst_vint['lead_rdate_year'] = fst_vint.lead_rdate.dt.year
fst_vint['lead_rdate_qtr'] = fst_vint.lead_rdate.dt.quarter

fst_vint['qtr'] = (fst_vint.lead_rdate_year - fst_vint.rdate_year) * 4 + (
    fst_vint.lead_rdate_qtr - fst_vint.rdate_qtr
)


# label last_report flag
fst_vint['last_report'] = (fst_vint.qtr.isnull()) | (fst_vint.qtr >= 2)
fst_vint = fst_vint.drop(['qtr'], axis=1)

fst_vint = fst_vint[
    (fst_vint['rdate'] <= enddate) & (fst_vint['rdate'] >= begdate)
].drop(['lag_rdate', 'lead_rdate'], axis=1)

# Add total number of 13f filers during each quarter
fst_vint = fst_vint.sort_values(['rdate', 'mgrno'])

# 统计每个报告期的机构总数
NumInst = (
    fst_vint.groupby(['rdate'])['mgrno']
    .count()
    .reset_index()
    .rename(columns={'mgrno': 'NumInst'})
)

# 通过报告期匹配，将当期机构总数添加到原表中
fst_vint = pd.merge(fst_vint, NumInst, how='left', on='rdate')
fst_vint = fst_vint.drop(['mgrname'], axis=1)

######################################
# Step 3                             #
# Extract Holdings and Adjust Shares #
######################################

# Map 13F's historical cusip to CRSP's permno information
# (CRSP CIZ format: historical cusip from stksecurityinfohist)
crsp = conn.raw_sql("""
    select distinct permno, cusip
    from crsp_m_stock.stksecurityinfohist
    where cusip != ''
    """)
# 建立cusip和permno的映射关系，方便后续将13F的持仓数据与CRSP的股票数据进行匹配

# The 13F holdings file has grown to over 100 million records, so Steps 3-5
# are written as functions and run one report year at a time (see below).
def extract_holdings(fst_vint):
    # holdings for the first-vintage reports in fst_vint only
    s34type3 = conn.raw_sql(
        f"""
        select fdate, mgrno, cusip, shares
        from tfn.s34type3
        where fdate between '{fst_vint.fdate.min():%Y-%m-%d}'
                        and '{fst_vint.fdate.max():%Y-%m-%d}'
        """,
        date_cols=['fdate'],
    )
# fdate 持仓报告发布日期、mgrno 机构管理者唯一编号、cusip 股票的历史 CUSIP 编码、shares 持有的股票数量


    # 将持仓明细与机构报告记录合并
    holdings_v1 = pd.merge(
        fst_vint, s34type3, how='inner', on=['fdate', 'mgrno']
    )

    # 匹配股票代码
    holdings_v2 = pd.merge(holdings_v1, crsp, how='inner', on='cusip')
    holdings_v2 = holdings_v2.drop(['cusip'], axis=1)
    return holdings_v2


######################################
# Step 4                             #
# Adjust Shares Using CRSP CFACSHR   #
# Align at Vintage Dates             #
######################################

# Sanity Checks for Duplicates - Ultimately, Should be 0 Duplicates
crsp_qend = crsp_qend.drop_duplicates(subset=['permno', 'qdate'])


def adjust_shares(holdings_v2):
    holdings = pd.merge(
        holdings_v2,
        crsp_qend[['qdate', 'permno', 'mthcumfacshr']],
        how='inner',
        left_on=['permno', 'fdate'],
        right_on=['permno', 'qdate'],
    )

    # Calculate Adjusted Shares
    holdings['shares_adj'] = holdings['shares'] * holdings['mthcumfacshr']
    holdings = holdings.drop(
        ['shares', 'qdate', 'mthcumfacshr', 'fdate'], axis=1
    )

    # Sanity Checks for Duplicates - Ultimately, Should be 0 Duplicates
    holdings = holdings.drop_duplicates(
        subset=['permno', 'rdate', 'mgrno']
    )
    return holdings


######################################
# Step 5                             #
# Calculate Institutional Measures   #
# At Security Level                  #
######################################


def io_measures(holdings):
    holdings = holdings[holdings['shares_adj'] > 0]# 仅保留正持仓

    # Number of Owners
    io_numowners = (# 按照股票和报告期进行分组，然后统计每组有多少条非缺失的持仓记录，得到 io_numowners 表。
        holdings.groupby(['permno', 'rdate'])['shares_adj']
        .count()
        .reset_index()
        .rename(columns={'shares_adj': 'numowners'})
    )

    # Number of Institutions 计算全部报告机构的数量
    io_numinst = (
        holdings.groupby(['permno', 'rdate'])['NumInst']
        .max()
        .reset_index()
        .rename(columns={'NumInst': 'numinst'})
    )

    # New Old Institutions and Total Shares held by institutions
    io_total = (
        holdings.groupby(['permno', 'rdate'])[
            ['first_report', 'last_report', 'shares_adj']# 对这三个字段按照股票和报告期分组求和
        ]
        .sum()
        .reset_index()
        .rename(
            columns={
                'first_report': 'newinst',
                'last_report': 'oldinst',
                'shares_adj': 'io_total',
            }
        )
    )

    # USS 计算机构持股数量的平方和
    tmp = holdings[['permno', 'rdate', 'shares_adj']].copy()
    tmp['shares_adj2'] = tmp['shares_adj'] ** 2
    io_uss = (
        tmp.groupby(['permno', 'rdate'])['shares_adj2']
        .sum()
        .reset_index()
        .rename(columns={'shares_adj2': 'io_ss'})
    )

    # combine various metrics together 合并前面得到的四张表
    io_metrics = pd.merge(
        io_numowners, io_numinst, how='inner', on=['permno', 'rdate']
    )
    io_metrics = pd.merge(
        io_metrics, io_total, how='inner', on=['permno', 'rdate']
    )
    io_metrics = pd.merge(
        io_metrics, io_uss, how='inner', on=['permno', 'rdate']
    )
    return io_metrics


# Run Steps 3-5 one report year at a time and stack the security-level
# measures. Each (permno, rdate) group falls within a single report year,
# so the result is the same as processing all holdings at once.
io_metrics_list = [] # 用于存储每一个年度计算完成的个股机构持股统计表
for yr in sorted(fst_vint.rdate.dt.year.unique()):# 遍历所有报告年份，依次执行 Step 3–5
    holdings_v2 = extract_holdings(fst_vint[fst_vint.rdate.dt.year == yr])
    holdings = adjust_shares(holdings_v2)
    io_metrics_list.append(io_measures(holdings))

io_metrics = pd.concat(io_metrics_list, ignore_index=True)# 将所有年度结果纵向拼接
print(# 输出样本统计信息
    f'{len(io_metrics):,} security-quarter records, '
    f'{io_metrics.rdate.min():%b %Y} - {io_metrics.rdate.max():%b %Y}'
)


# Calculate IO DBreadth and Concentration Metrics

# 机构持股集中度 HHI
io_metrics['ioc_hhi'] = io_metrics['io_ss'] / (io_metrics['io_total'] ** 2)

# numowners	当期持有该股票的机构数量
# oldinst	当期持有该股票，但下一期退出报告样本的机构数量
# d_owner	当期持有该股票且下一期仍在报告样本中的机构数量
io_metrics['d_owner'] = io_metrics['numowners'] - io_metrics['oldinst']
io_metrics = io_metrics.sort_values(['permno', 'rdate'])

# Create lag_numinst and lag_d_owner for breadth calculation
# 获取上一期机构统计量
io_metrics['lag_numinst'] = io_metrics.groupby(['permno'])[
    'numinst'
].shift(1)
io_metrics['lag_d_owner'] = io_metrics.groupby(['permno'])[
    'd_owner'
].shift(1)

# Calculate change in breadth (dbreath)计算持股广度变化
io_metrics['dbreadth'] = (
    (io_metrics['numowners'] - io_metrics['newinst'])
    - io_metrics['lag_d_owner']
) / io_metrics['lag_numinst']

# Keep only relevant columns 保留最终需要的字段
io_metrics = io_metrics[
    ['permno', 'rdate', 'numowners', 'io_total', 'ioc_hhi', 'dbreadth']
]


######################################
# Step 6                             #
# Add CRSP Market Data to Holdings   #
# At Calendar Quarter End            #
######################################

# Note: a right join is necessary to indentify common stocks
# with no 13F data
io_ts = pd.merge(# 合并机构持股表与行情表
    io_metrics,
    crsp_qend[['permno', 'qdate', 'p', 'tso', 'me']],
    how='right',
    left_on=['permno', 'rdate'],
    right_on=['permno', 'qdate'],
)
io_ts = io_ts.sort_values(['permno', 'rdate'])

# keep only records with tso>0 剔除总股本异常的股票，仅保留总股本>0的观测值
io_ts = io_ts[io_ts['tso'] > 0]
io_ts['ior'] = (io_ts['io_total'] / io_ts['tso']).fillna(0)# 计算机构持股比例 IOR
io_ts['io_missing'] = np.where(io_ts['rdate'].isna(), 1, 0)# 标记没有机构持仓记录的股票
io_ts['io_g1'] = np.where(io_ts['ior'] > 1, 1, 0)# 标记机构持股比例超过 100% 的异常记录

# fill in missing rdate with valid qdate
io_ts['rdate'] = np.where(# 补全报告期日期
    io_ts['rdate'].isna(), io_ts['qdate'], io_ts['rdate']
)

######################################
# Step 7                             #
# Final Table and Plotting           #
######################################

# Sanity check for duplicates 检查重复记录并排序
io_ts = io_ts.drop_duplicates(subset=['rdate', 'permno']).sort_values(
    ['rdate', 'permno']
)

# Calculate summary statistics

# ncomps - # of Common Stock Securities in CRSP
# ncomps_no13f - # of Stocks in CRSP without 13F Data
# 计算每个报告期的基础统计量
io_stats = (
    io_ts.groupby(['rdate'])# 只按照 rdate 分组，不再按照股票代码分组。
    .agg({'ior': 'count', 'io_missing': 'sum', 'io_g1': 'sum'})
    .reset_index()
    .rename(
        columns={
            'ior': 'ncomps',# 当期具有有效 IOR 的股票总数
            'io_missing': 'ncomps_no13f',# 当期未匹配到 13F 持股记录的股票数量
            'io_g1': 'sum_io_g1',# 	当期机构持股比例超过 100% 的股票数量
        }
    )
)

# Medians 计算每个报告期的中位数
io_median = (
    io_ts.groupby(['rdate'])[['ior', 'ioc_hhi', 'io_missing']]
    .median()
    .reset_index()
) # 作者计算的是每个报告期内所有股票的横截面中位数。
# - IOR 的中位数包含补零的股票。
# - HHI 的中位数自动忽略缺失值，因此只根据有实际持仓记录的股票计算。

# Combine statistics in one df 合并两张统计表
io_stats = pd.merge(io_stats, io_median, how='inner', on='rdate')

# fraction of companies without 13f 当期未匹配到机构持仓的股票数/当期有效股票总数
io_stats['io_missing'] = io_stats['ncomps_no13f'] / io_stats['ncomps']

# fraction of companies with IOR > 1 当期IOR超过100%的股票比例
io_stats['io_g1'] = io_stats['sum_io_g1'] / io_stats['ncomps']
io_stats = io_stats.drop('sum_io_g1', axis=1)


# Time series of IO statistics of US common stocks
STATS = [ # 定义需要绘制的变量
    ('ior', 'ior: median IO ratio', '#2a78d6'),
    ('io_missing', 'io_missing: share without 13F data', '#eb6834'),
    ('ioc_hhi', 'ioc_hhi: median ownership concentration', '#1baf7a'),
    ('io_g1', 'io_g1: share with IO ratio above 1', '#eda100'),
]

# 创建画布并循环绘制折线
fig = go.Figure()
for col, label, color in STATS:
    fig.add_trace(
        go.Scatter(
            x=io_stats['rdate'],
            y=io_stats[col],
            name=label,
            mode='lines',
            line=dict(color=color, width=2),
            hovertemplate='%{y:.3f}<extra>' + col + '</extra>',
        )
    )

# 设置图形格式
fig.update_layout(
    title=dict(
        text='Time Series of IO Statistics of US Common Stocks'
        '<br><sup style="color:#52514e">Median Statistics, '
        f'{io_stats.rdate.min():%b %Y}\u2013{io_stats.rdate.max():%b %Y}'
        '</sup>',
        x=0,
        xanchor='left',
    ),
    template='plotly_white',
    height=560,
    margin=dict(l=70, r=40, t=90, b=150),
    font=dict(
        family='Inter, system-ui, sans-serif', size=13, color='#0b0b0b'
    ),
    paper_bgcolor='#fcfcfb',
    plot_bgcolor='#fcfcfb',
    hovermode='x unified',
    legend=dict(orientation='h', x=0, y=-0.18, yanchor='top'),
    xaxis=dict(
        title='Report Date',
        showgrid=False,
        ticks='outside',
        tickcolor='#c3c2b7',
        linecolor='#c3c2b7',
        range=[io_stats.rdate.min(), io_stats.rdate.max()],
    ),
    yaxis=dict(gridcolor='#ecebe7', zeroline=False),
)
fig.show()


######################################
# Step 8                             #
# IO Trends by Size Portfolios       #
######################################

io_bucket = io_ts # 创建市值分组使用的数据表

# Assign stocks into quintiles at each quarter based on market cap
# Exclude Companies with Missing Mktcap Info at Quarter End
# 每个报告期按市值进行五分组
io_bucket['bucket'] = io_bucket.groupby('rdate')['me'].transform(
    lambda x: pd.qcut(x, 5, labels=False)
)
io_bucket['bucket'] = io_bucket['bucket'] + 1

# Censor ior at maximum 100% 将IOR的最大值限制在100%
io_bucket['ior'] = np.where(io_bucket['ior'] > 1, 1, io_bucket['ior'])

# Caculate IO Mean by Size Bucket 计算每个市值组的平均持股比例
io_bucket_mean = (
    io_bucket.groupby(['rdate', 'bucket'])['ior'].mean().reset_index()
)

# Transpose df for plotting 将长表转换为宽表
io_bucket_ts = io_bucket_mean.pivot(
    index='rdate', columns='bucket', values='ior'
).reset_index()
io_bucket_ts = io_bucket_ts.rename(
    columns={
        1.0: 'IOR 1 Small',
        2.0: 'IOR 2',
        3.0: 'IOR 3',
        4.0: 'IOR 4',
        5.0: 'IOR 5 Large',
    }
)

# Plot Time Series of IO Ratio by Size Quintiles
# size quintiles on a sequential scale: small (light) to large (dark)
QUINTS = [ # 设置五个市值组的绘图颜色
    ('IOR 1 Small', '#86b6ef'),
    ('IOR 2', '#5598e7'),
    ('IOR 3', '#2a78d6'),
    ('IOR 4', '#1c5cab'),
    ('IOR 5 Large', '#104281'),
]

# end labels: nudge apart labels whose values are within 3 points
# 处理折线末端的标签
ends = {col: io_bucket_ts[col].dropna().iloc[-1] for col, _ in QUINTS}
shift = {col: 0 for col in ends}
order = sorted(ends, key=ends.get)
for lo, hi in zip(order, order[1:]):
    if ends[hi] - ends[lo] < 0.03:
        shift[lo] -= 7
        shift[hi] += 7

fig = go.Figure()
for col, color in QUINTS:
    fig.add_trace(
        go.Scatter(
            x=io_bucket_ts['rdate'],
            y=io_bucket_ts[col],
            name=col,
            mode='lines',
            line=dict(color=color, width=2),
            hovertemplate='%{y:.1%}<extra>' + col + '</extra>',
        )
    )
    fig.add_annotation(
        x=io_bucket_ts['rdate'].iloc[-1],
        y=ends[col],
        text=f'<b>{col.split()[1]}</b> {ends[col]:.0%}',
        showarrow=False,
        xanchor='left',
        xshift=8,
        yshift=shift[col],
        font=dict(size=12, color='#0b0b0b'),
    )
fig.update_layout(
    title=dict(
        text='Time Series of IO Ratio - by Size Buckets'
        '<br><sup style="color:#52514e">Mean IO ratio within each '
        'market-cap quintile (censored at 100%), '
        f'{io_bucket_ts.rdate.min():%b %Y}\u2013'
        f'{io_bucket_ts.rdate.max():%b %Y}'
        '</sup>',
        x=0,
        xanchor='left',
    ),
    template='plotly_white',
    height=560,
    margin=dict(l=70, r=90, t=90, b=150),
    font=dict(
        family='Inter, system-ui, sans-serif', size=13, color='#0b0b0b'
    ),
    paper_bgcolor='#fcfcfb',
    plot_bgcolor='#fcfcfb',
    hovermode='x unified',
    legend=dict(orientation='h', x=0, y=-0.18, yanchor='top'),
    xaxis=dict(
        title='Report Date',
        showgrid=False,
        ticks='outside',
        tickcolor='#c3c2b7',
        linecolor='#c3c2b7',
        range=[io_bucket_ts.rdate.min(), io_bucket_ts.rdate.max()],
    ),
    yaxis=dict(tickformat='.0%', gridcolor='#ecebe7', zeroline=False),
)
fig.show()