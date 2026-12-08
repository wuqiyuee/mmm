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