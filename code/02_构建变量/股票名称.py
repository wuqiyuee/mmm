# 按照上市公司基本信息变更表 生成一张日度股票名称表
# %%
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


### 输出结果
# %%
from pathlib import Path

output_dir = Path(
    '/Volumes/苹果资料/mmm复现数据包/中间结果/02_变量构造结果/股票名称'
)
output_dir.mkdir(parents=True, exist_ok=True)

# 股票代码 × 曾用名，供持仓名称核对
stkcd_names.to_csv(
    output_dir / '股票曾用名对照表.csv',
    index=False,
    encoding='utf-8-sig',
)

# 股票代码 × 交易日，供查询当时的股票简称
daily_name.to_csv(
    output_dir / '日度股票名称表.csv.gz',
    index=False,
    encoding='utf-8-sig',
    compression='gzip',
    date_format='%Y-%m-%d',
    chunksize=200_000,
)