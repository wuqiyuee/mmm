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
)

# Keep first vintage with holding data for each mgrno-rdate combo
min_fdate = (
    fst_vint.groupby(['mgrno', 'rdate'])['fdate'].min().reset_index()
)# 保留最早的版本

# Merge back with the fst_vint data to keep only the first vintage records
fst_vint = pd.merge(
    fst_vint, min_fdate, how='inner', on=['mgrno', 'rdate', 'fdate']
)

# Sort by mgrno and rdate and create lag_rdate to calculate gap
fst_vint = fst_vint.sort_values(['mgrno', 'rdate'])
fst_vint['lag_rdate'] = fst_vint.groupby(['mgrno'])['rdate'].shift(1)

# Number of quarters gap between rdate and lag_rdate
fst_vint['rdate_year'] = fst_vint.rdate.dt.year
fst_vint['rdate_qtr'] = fst_vint.rdate.dt.quarter

fst_vint['lag_rdate_year'] = fst_vint.lag_rdate.dt.year
fst_vint['lag_rdate_qtr'] = fst_vint.lag_rdate.dt.quarter

fst_vint['qtr'] = (fst_vint.rdate_year - fst_vint.lag_rdate_year) * 4 + (
    fst_vint.rdate_qtr - fst_vint.lag_rdate_qtr
)


# label first_report flag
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

NumInst = (
    fst_vint.groupby(['rdate'])['mgrno']
    .count()
    .reset_index()
    .rename(columns={'mgrno': 'NumInst'})
)

fst_vint = pd.merge(fst_vint, NumInst, how='left', on='rdate')
fst_vint = fst_vint.drop(['mgrname'], axis=1)