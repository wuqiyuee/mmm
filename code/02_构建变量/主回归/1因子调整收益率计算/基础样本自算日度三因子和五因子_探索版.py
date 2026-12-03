"""逐单元查看基础样本自算日度三因子和五因子的计算过程。

从上往下运行。第 00 格选择区间、预览交易日和股票，第 03 格查看上年末
与六月换组，第 04 格查看当天加权和空组，第 05 格合并全区间结果，
第 06 格保存。重新查看第 04 格时，从第 03 格重新读取。
"""

# %% 00. 设置计算区间和预览对象
from pathlib import Path
from itertools import chain
import argparse
import re
import sys

import numpy as np
import pandas as pd

source_file = globals().get('__file__')
running_as_script = (
    __name__ == '__main__'
    and source_file is not None
    and Path(sys.argv[0]).resolve() == Path(source_file).resolve()
)
ROOT = (
    Path(source_file).resolve().parents[4]
    if running_as_script
    else Path('/Volumes/苹果资料/mmm复现数据包')
)

INPUT_DIR = ROOT / 'input/CSMAR'
BASE_SAMPLE_FILE = ROOT / '中间结果/01_清洗后样本/基础清洗后个股日度样本索引_td.csv'
OUTPUT_DIR = ROOT / '中间结果/02_变量构造结果/因子调整收益率/基础样本自算日度因子'
OUTPUT_NAMES = {
    (3, 0): '日度三因子.csv',
    (5, 1): '日度五因子.csv',
    (5, 2): '日度五因子_2x2.csv',
    (5, 3): '日度五因子_2x2x2x2.csv',
}
DIAGNOSTIC_NAMES = ('形成期筛选诊断.csv', '日度筛选诊断.csv', '组合空组诊断.csv')
RATE_FILE = (
    INPUT_DIR / '金融机构人民币存贷款基准利率调整表（1952-09-15至2025-05-20）'
    / 'MBK_FINRMBDEPOSITLOAND.csv'
)
START = pd.Timestamp('2000-01-01')
END = pd.Timestamp('2026-08-19')
SME_MERGER = pd.Timestamp('2021-04-06')
PROFIT_CHANGE = pd.Timestamp('2023-07-01')
MARKETS = (1, 4, 16, 32)  # 沪深主板、创业板、科创板
MAIN_BOARD = (1, 4)
CAP_COLUMNS = ['Dsmvosd', 'Dsmvtll', 'Dsmvtl2', 'Dsmvtl3']
WEIGHTS = {1: 'float_cap', 2: 'total_cap'}
FACTOR_NAMES = {
    'RiskPremium': '市场风险溢价', 'SMB': '规模', 'HML': '价值',
    'RMW': '盈利能力', 'CMA': '投资',
}
FACTORS = {3: ('RiskPremium', 'SMB', 'HML'), 5: tuple(FACTOR_NAMES)}
FIVE_FACTOR_METHODS = {1: '2×3', 2: '2×2', 3: '2×2×2×2'}
# 结果键为（因子数，国泰安组合类型）。三因子用 0 占位。
RESULT_KEYS = ((3, 0), (5, 1), (5, 2), (5, 3))
# 16 个联合组合依次按规模、账面市值比、盈利和投资交叉。
JOINT_GROUP_COLUMNS = ('size_group', 'bm5_group_2', 'op_group_2', 'inv_group_2')
WEIGHT_NAMES = {1: '流通市值', 2: '总市值'}
FEATURE_NAMES = {'bm3': '三因子价值', 'bm5': '五因子价值', 'op': '盈利能力', 'inv': '投资增长'}
FEATURE_FACTORS = {'bm3': 'HML', 'bm5': 'HML', 'op': 'RMW', 'inv': 'CMA'}
GROUP_LEVELS = {
    'size_group': ('S', 'B'),  # 小盘、大盘。
    **{f'{feature}_group': ('L', 'M', 'H') for feature in FEATURE_NAMES},
    **{column: ('L', 'H') for column in JOINT_GROUP_COLUMNS[1:]},
}

input_dir = INPUT_DIR
rate_file = RATE_FILE
output_dir = OUTPUT_DIR
sample_start = START
sample_end = END
preview_date = None  # 例如 '2025-07-01'。留空时查看计算区间内的首个交易日。
preview_stock_code = None  # 例如 '000002'。留空时各阶段展示前五只股票。


# %% 01. 定义数据读取、换组、日收益和保存函数
def input_path(folder, filename):
    matches = sorted(folder.glob(f'*/{filename}'))
    if len(matches) != 1:
        raise ValueError(f'{folder} 应有一份 {filename}，找到 {len(matches)} 份')
    return matches[0]


def factor_return_columns(model):
    """按正式输出顺序返回指定模型的因子收益列名。"""
    return [f'{factor}{weight}' for factor in FACTORS[model] for weight in WEIGHTS]


def load_base_sample(sample_file, required_dates, end_year):
    """用股票代码和交易日期识别项目基础资格。"""
    sample = pd.read_csv(
        sample_file, usecols=['Stkcd', 'Trddt'],
        dtype={'Stkcd': 'int32'}, parse_dates=['Trddt'],
    ).rename(columns={'Trddt': 'date'})
    if sample['date'].isna().any() or sample.duplicated(['Stkcd', 'date']).any():
        raise ValueError('基础样本索引存在空日期或重复的股票和交易日')
    missing = required_dates.difference(pd.DatetimeIndex(sample['date'].unique()))
    if not missing.empty:
        raise ValueError(f'基础样本索引缺少 {len(missing)} 个所需交易日，首个为 {missing[0].date()}')
    sample = sample.loc[sample['date'].dt.year.between(1998, end_year)]
    return {
        int(year): pd.MultiIndex.from_frame(rows)
        for year, rows in sample.groupby(sample['date'].dt.year, sort=False)
    }


def load_financials(input_dir):
    """读取年末合并报表及公告日期，供六月换组按可得时间筛选。"""
    # 账面权益所需科目，以及计算资产增长所需的总资产。
    balance_items = {
        'A003000000': 'equity', 'A002208000': 'tax_liability',
        'A001222000': 'tax_asset', 'A003112101': 'preferred_stock',
        'A001000000': 'assets',
    }
    income_items = {
        'B001101000': 'revenue', 'B001201000': 'cost',
        'B001209000': 'selling_expense', 'B001210000': 'admin_expense',
    }
    keys = ['Stkcd', 'year']
    tables = []
    for filename, columns, filter_col, filter_value in (
        ('FS_Combas.csv', balance_items, 'Typrep', 'A'),
        ('FS_Comins.csv', income_items, 'Typrep', 'A'),
        ('IAR_Rept.csv', {'Annodt': 'announced'}, 'Reptyp', 4),
    ):
        table = pd.read_csv(
            input_path(input_dir, filename),
            usecols=['Stkcd', 'Accper', filter_col, *columns],
            dtype={'Stkcd': 'int32', 'Accper': str},
        )
        keep = (
            table['Accper'].str.fullmatch(r'\d{4}-12-31', na=False)
            & table[filter_col].eq(filter_value)
        )
        table = table.loc[keep].copy()
        table['year'] = table['Accper'].str[:4].astype(int)
        tables.append(table.rename(columns=columns)[[*keys, *columns.values()]])

    balance, income, reports = tables
    # 圣方科技年报确认 2009、2010 年无营业收支，补回导出表中的空值。
    # https://static.cninfo.com.cn/finalpage/2011-01-08/58879029.PDF#page=28
    no_operations = income['Stkcd'].eq(620) & income['year'].isin((2009, 2010))
    income.loc[no_operations, ['revenue', 'cost']] = (
        income.loc[no_operations, ['revenue', 'cost']].fillna(0)
    )
    reports['announced'] = pd.to_datetime(reports['announced'], format='%Y-%m-%d', errors='coerce')
    # 年份加一后合并，让本年和上年总资产进入同一行。
    previous = balance[[*keys, 'assets']].rename(columns={'assets': 'previous_assets'})
    previous['year'] += 1
    data = balance.merge(previous, on=keys, how='left', validate='one_to_one')
    data = data.merge(income, on=keys, how='left', validate='one_to_one')
    data = data.merge(reports, on=keys, how='left', validate='one_to_one')

    # 账面权益等于所有者权益加递延所得税负债，减递延所得税资产和优先股。
    data['book'] = (
        data['equity'] + data['tax_liability'].fillna(0)
        - data['tax_asset'].fillna(0) - data['preferred_stock'].fillna(0)
    )
    # 营收减成本、销售费用和管理费用。两项费用缺失按零处理。
    data['operating_profit'] = (
        data['revenue'] - data['cost']
        - data['selling_expense'].fillna(0) - data['admin_expense'].fillna(0)
    )
    # 投资增长等于本年总资产除以上年总资产再减一，两年总资产均须为正。
    data['inv'] = (
        data['assets'].where(data['assets'].gt(0))
        .div(data['previous_assets'].where(data['previous_assets'].gt(0))) - 1
    )
    return data[['Stkcd', 'year', 'announced', 'book', 'operating_profit', 'inv']]


def load_share_structure(input_dir):
    paths = sorted((input_dir / '专题研究系列-事件研究').glob('*/ER_Structure.csv'))
    if len(paths) != 1:
        raise ValueError(f'股本变动事件表应有一份，实际找到 {len(paths)} 份')
    shares = pd.read_csv(
        paths[0],
        usecols=['Symbol', 'ChangeDate', 'DeclareDate', 'TradableSharesB',
                 'TradableSharesH', 'TradeSharesTotal'],
        dtype={'Symbol': 'int32'},
    ).rename(columns={'Symbol': 'Stkcd', 'ChangeDate': 'date'})
    for col in ('date', 'DeclareDate'):
        shares[col] = pd.to_datetime(shares[col], format='%Y-%m-%d', errors='coerce')
    # B 股标记用于选择总市值口径。B 股或 H 股标记用于五因子年末市值。
    shares['has_b_shares'] = shares['TradableSharesB'].gt(0)
    shares['cross_listed'] = shares['has_b_shares'] | shares['TradableSharesH'].gt(0)
    return shares.dropna(subset=['date']).sort_values('date', kind='stable')


def load_public_offerings(input_dir):
    """公开增发新股上市日与预案公告日不同，上市首日改用前收盘价计算收益。"""
    paths = sorted((input_dir / '专题研究系列-事件研究').glob('*/ER_PublicOffering.csv'))
    if len(paths) != 1:
        raise ValueError(f'公开增发事件表应有一份，实际找到 {len(paths)} 份')
    events = pd.read_csv(
        paths[0],
        usecols=['Symbol', 'DeclareDate', 'ListedDate'],
        parse_dates=['DeclareDate', 'ListedDate'],
    ).dropna(subset=['Symbol', 'ListedDate'])
    events['Stkcd'] = events['Symbol'].astype('int32')
    # 预案公告早于上市日的记录才是新股上市；同日公告的多为存量发行。
    listed_after_declaration = events['DeclareDate'].lt(events['ListedDate'])
    return events.loc[listed_after_declaration].drop_duplicates(['Stkcd', 'ListedDate'])[
        ['Stkcd', 'ListedDate']
    ]


def read_daily_years(input_dir, end_year, trading_days, shares, companies, public_offerings):
    """按原始下载分卷读取。保留停牌填充行供月底和市场权重计算。"""
    directory = input_dir / '个股日度收益率（升级测试）1995-01-01至2026'
    columns = [
        'Stkcd', 'Trddt', 'Markettype', 'Filling', 'Dretwd', 'Clsprc', 'PreClosePrice',
        *CAP_COLUMNS,
    ]
    types = {'Stkcd': 'int32', 'Markettype': 'int16', 'Filling': 'int8'}
    flags = shares[['Stkcd', 'date', 'has_b_shares', 'cross_listed']]
    offering_keys = pd.MultiIndex.from_frame(public_offerings[['Stkcd', 'ListedDate']])
    for folder in sorted(directory.iterdir()):
        years = re.findall(r'\d{4}', folder.name)
        if not years or int(years[0]) > end_year or int(years[-1]) < 1998:
            continue
        chunks = []
        for file in sorted(folder.glob('TRDNEW_Dalyr*.csv')):
            for chunk in pd.read_csv(file, usecols=columns, dtype=types, chunksize=400_000):
                year = chunk['Trddt'].str[:4].astype('int16')
                keep = year.between(1998, end_year) & chunk['Markettype'].isin(MARKETS)
                if keep.any():
                    chunks.append(chunk.loc[keep].assign(year=year[keep]))
        if not chunks:
            continue
        data = pd.concat(chunks, ignore_index=True)
        del chunks
        for year, part in data.groupby('year', sort=True):
            daily_quotes = part.rename(columns={'Trddt': 'date'}).drop(columns='year')
            daily_quotes['date'] = pd.to_datetime(daily_quotes['date'], format='%Y-%m-%d')
            daily_quotes = daily_quotes.loc[daily_quotes['date'].isin(trading_days)]
            daily_quotes = daily_quotes.sort_values('date').reset_index(drop=True)
            if daily_quotes.duplicated(['Stkcd', 'date']).any():
                raise ValueError(f'{year} 年个股行情存在重复的股票和交易日')
            daily_quotes = pd.merge_asof(daily_quotes, flags, on='date', by='Stkcd')
            # 有 B 股时优先用分别计价的总市值，缺失时回退至 Dsmvtl2。
            daily_quotes['daily_total_cap'] = daily_quotes['Dsmvtl3'].where(
                daily_quotes['has_b_shares'].eq(True), daily_quotes['Dsmvtl2']
            ).fillna(daily_quotes['Dsmvtl2'])
            # 将总市值调整额中的正差额计入流通市值。
            daily_quotes['daily_float_cap'] = daily_quotes['Dsmvosd'] + (
                daily_quotes['daily_total_cap'] - daily_quotes['Dsmvtll']
            ).clip(lower=0)
            issue_price = daily_quotes['Stkcd'].map(companies['Ipoprc'])
            listed_today = daily_quotes['date'].eq(
                daily_quotes['Stkcd'].map(companies['Listdt'])
            ) & issue_price.gt(0)
            # 上市首日有有效发行价时按发行价计算收益。
            daily_quotes['offer_return'] = daily_quotes['Dretwd'].where(
                ~listed_today, daily_quotes['Clsprc'].div(issue_price) - 1
            )
            # 公开增发新股上市日按前收盘价计算收益。
            offering_listed_today = pd.MultiIndex.from_frame(
                daily_quotes[['Stkcd', 'date']]
            ).isin(offering_keys)
            daily_quotes['offer_return'] = daily_quotes['offer_return'].where(
                ~offering_listed_today,
                daily_quotes['Clsprc'].div(daily_quotes['PreClosePrice']) - 1,
            )
            yield int(year), daily_quotes.drop(
                columns=[*CAP_COLUMNS, 'has_b_shares', 'PreClosePrice'],
            )


def last_actual_trades(previous, daily_quotes, cutoff):
    """保留截至年末最近的合格真实交易及有效流通市值。"""
    cols = ['Stkcd', 'date', 'daily_float_cap']
    cap = daily_quotes['daily_float_cap']
    sample = daily_quotes.loc[
        daily_quotes['eligible'] & daily_quotes['Filling'].eq(0)
        & daily_quotes['date'].le(cutoff) & np.isfinite(cap) & cap.gt(0), cols
    ]
    if previous is not None:
        sample = pd.concat([previous.reset_index(), sample], ignore_index=True)
    return sample.sort_values('date').drop_duplicates('Stkcd', keep='last').set_index('Stkcd')


def form_portfolios(
    june_quotes, december_quotes, annual_reports, shares,
    june_end, december_end, latest_december_trades, preview=None,
):
    """上年末和六月末分别筛选资格，再划分断点并取两个截面的交集。"""
    eligible_june = june_quotes.loc[june_quotes['eligible']]
    june_cap = eligible_june['daily_float_cap']
    valid_june_cap = np.isfinite(june_cap) & june_cap.gt(0)
    june_members = eligible_june.loc[valid_june_cap].set_index('Stkcd').copy()
    december_features = december_quotes.loc[december_quotes['eligible']].set_index('Stkcd').copy()
    # 特征组合持有期内固定使用六月末市值。
    june_members['float_cap'] = june_members['daily_float_cap']
    june_members['total_cap'] = june_members['daily_total_cap']

    december_features['value_cap3'] = december_features['daily_float_cap']
    # 五因子对有年末股本明细的跨市场上市公司使用流通股数乘年末收盘价。
    year_end = pd.Timestamp(june_end.year - 1, 12, 31)
    year_end_shares = shares.loc[
        shares['date'].eq(year_end) & shares['DeclareDate'].le(june_end)
    ].set_index('Stkcd').reindex(december_features.index)
    cross_listed = (
        december_features['cross_listed'].eq(True) | year_end_shares['cross_listed'].eq(True)
    )
    shares_count = year_end_shares['TradeSharesTotal']
    cross_listed_cap = (
        shares_count.where(cross_listed & shares_count.gt(0)) * december_features['Clsprc'] / 1000
    )
    december_features['value_cap5'] = cross_listed_cap.fillna(december_features['daily_float_cap'])

    # 年末停牌填充且有有效的最近成交市值时，三因子和五因子均替换。
    actual = latest_december_trades.reindex(december_features.index)
    use_actual = december_features['Filling'].eq(1) & actual['daily_float_cap'].notna()
    for col in ('value_cap3', 'value_cap5'):
        december_features[col] = december_features[col].mask(use_actual, actual['daily_float_cap'])

    june_main = june_members['Markettype'].isin(MAIN_BOARD)
    december_main = december_features['Markettype'].isin(MAIN_BOARD)
    if june_end < SME_MERGER:
        # 两套断点都按六月换组时的板块状态选主板。中小板股票仍能入组。
        june_main &= ~june_members.index.to_series().between(2000, 3999)
        december_main &= ~december_features.index.to_series().between(2000, 3999)
    size_breakpoint = june_members.loc[june_main, 'float_cap'].median()
    june_members['size_group'] = np.where(june_members['float_cap'].ge(size_breakpoint), 'B', 'S')
    if pd.isna(size_breakpoint):
        june_members['size_group'] = np.nan

    # 年报在六月末或之前公布才进入特征计算。
    reports = annual_reports.loc[annual_reports['Stkcd'].isin(december_features.index)]
    available_reports = reports.loc[reports['announced'].le(june_end)].copy()
    before_change = june_end.year < PROFIT_CHANGE.year
    book = available_reports['book']
    # 沿用复刻版的权益分母条件，金融股的资格由基础样本索引统一判定。
    valid_equity = book.ne(0) if before_change else book.gt(0)
    profit_equity = book.where(np.isfinite(book) & valid_equity)
    available_reports['op'] = available_reports['operating_profit'].div(profit_equity)
    december_features = december_features.join(
        available_reports.set_index('Stkcd')[['announced', 'book', 'op', 'inv']],
        validate='one_to_one',
    )
    # 账面权益除以年末市值，市值由千元换成元。
    for feature_name, cap in (('bm3', 'value_cap3'), ('bm5', 'value_cap5')):
        cap_values = december_features[cap]
        valid_cap = cap_values.where(np.isfinite(cap_values) & cap_values.gt(0))
        positive_book = december_features['book'].where(december_features['book'].gt(0))
        december_features[feature_name] = positive_book.div(valid_cap * 1000)

    # 主板股票的第 30 和第 70 百分位用于三分。
    feature_group_columns = [f'{name}_group' for name in FEATURE_NAMES]
    for feature_name in FEATURE_NAMES:
        group_column = f'{feature_name}_group'
        values = december_features[feature_name].where(np.isfinite(december_features[feature_name]))
        december_features[feature_name] = values
        low, high = values.loc[december_main].quantile([0.30, 0.70])
        december_features[group_column] = pd.Series(
            np.select(
                [values.ge(high), values.lt(low), values.notna() & pd.notna(low)],
                ['H', 'L', 'M'], default='',
            ),
            index=values.index,
        ).replace('', np.nan)

    # 两种二分口径都以主板各项特征的中位数为断点。
    for feature_name in ('bm5', 'op', 'inv'):
        group_column = f'{feature_name}_group_2'
        values = december_features[feature_name]
        midpoint = values.loc[december_main].median()
        december_features[group_column] = pd.Series(
            np.select([values.ge(midpoint), values.lt(midpoint)], ['H', 'L'], default=''),
            index=values.index,
        ).replace('', np.nan)
        feature_group_columns.append(group_column)

    sized_members = june_members.loc[june_members['size_group'].notna()]
    labels = sized_members[['size_group', *WEIGHTS.values()]].join(
        december_features[feature_group_columns], how='inner', validate='one_to_one',
    ).reset_index()
    total_cap = labels['total_cap']
    counts = [
        (december_end, '上年末通过基础资格', len(december_quotes), len(december_features)),
        (december_end, '上年末合格股票有对应财年资产负债表', len(december_features), len(reports)),
        (december_end, '上年末合格填充记录用实际成交市值回填',
         december_features['Filling'].eq(1).sum(), use_actual.sum()),
        (june_end, '对应财年年报有公告日', len(reports), reports['announced'].notna().sum()),
        (june_end, '年报截至换组日已公告', reports['announced'].notna().sum(), len(available_reports)),
        (june_end, '六月末通过基础资格', len(june_quotes), len(eligible_june)),
        (june_end, '六月末流通市值有效', len(eligible_june), len(june_members)),
        (june_end, '六月末用于规模断点的主板股票', len(june_members), june_main.sum()),
        (june_end, '六月末有规模标签', len(june_members), len(sized_members)),
        (june_end, '有效规模标签与上年末合格股票取交集', len(sized_members), len(labels)),
        (june_end, '形成期有效总市值',
         len(labels), (np.isfinite(total_cap) & total_cap.gt(0)).sum()),
    ]
    for feature, title in FEATURE_NAMES.items():
        valid_feature = december_features[feature].notna()
        counts.extend([
            (june_end, f'上年末合格股票有有效{title}', len(december_features), valid_feature.sum()),
            (june_end, f'用于{title}断点的主板股票', valid_feature.sum(),
             (valid_feature & december_main).sum()),
        ])
    for column in feature_group_columns:
        feature = column.split('_')[0]
        split_name = '二分' if column.endswith('_2') else '三分'
        counts.append((
            june_end, f'形成期有{FEATURE_NAMES[feature]}{split_name}标签',
            len(labels), labels[column].notna().sum(),
        ))

    count_table = pd.DataFrame(counts, columns=['检查日期', '阶段', '筛选前股票数', '筛选后股票数'])
    count_table.insert(0, '换组年', june_end.year)
    count_table['剔除股票数'] = count_table['筛选前股票数'] - count_table['筛选后股票数']
    if preview is not None:
        preview.update(
            formation_counts=count_table,
            december_quotes=december_quotes[
                ['Stkcd', 'date', 'eligible', 'Filling', 'daily_float_cap']
            ],
            december_features=december_features.assign(
                actual_cap_date=actual['date'].where(use_actual),
            ).reset_index()[
                ['Stkcd', 'date', 'value_cap3', 'value_cap5', 'actual_cap_date', 'announced', 'book',
                 *FEATURE_NAMES, *feature_group_columns]
            ],
            june_quotes=june_quotes[
                ['Stkcd', 'date', 'eligible', 'Filling', 'daily_float_cap', 'daily_total_cap']
            ],
            labels=labels,
        )
    return labels, count_table


def make_ff_2x3_factors(group_returns: pd.DataFrame, feature_name: str) -> pd.DataFrame:
    """由六组收益计算规模收益差和特征收益差。"""
    columns = ['size_group', f'{feature_name}_group']
    groups = pd.MultiIndex.from_product([GROUP_LEVELS[column] for column in columns], names=columns)
    wide_returns = group_returns.pivot(
        index='date', columns=columns, values='portfolio_return'
    ).reindex(columns=groups)

    daily_spreads = pd.DataFrame(index=wide_returns.index)
    daily_spreads[f'size_{feature_name}'] = (
        (wide_returns[('S', 'L')] + wide_returns[('S', 'M')] + wide_returns[('S', 'H')]) / 3
        - (wide_returns[('B', 'L')] + wide_returns[('B', 'M')] + wide_returns[('B', 'H')]) / 3
    )
    daily_spreads[feature_name] = (
        (wide_returns[('S', 'H')] + wide_returns[('B', 'H')]) / 2
        - (wide_returns[('S', 'L')] + wide_returns[('B', 'L')]) / 2
    )

    return daily_spreads.rename_axis('date')


def make_ff_2x2_factors(group_returns, feature_name):
    """用规模与单项特征交叉得到的四个组合计算收益差。"""
    columns = ['size_group', f'{feature_name}_group_2']
    four_groups = pd.MultiIndex.from_product([('S', 'B'), ('L', 'H')], names=columns)
    wide_returns = group_returns.pivot(
        index='date', columns=columns, values='portfolio_return'
    ).reindex(columns=four_groups)
    small_low, small_high = wide_returns[('S', 'L')], wide_returns[('S', 'H')]
    big_low, big_high = wide_returns[('B', 'L')], wide_returns[('B', 'H')]
    return pd.DataFrame({
        f'size_{feature_name}': (small_low + small_high) / 2 - (big_low + big_high) / 2,
        feature_name: (small_high + big_high) / 2 - (small_low + big_low) / 2,
    }, index=wide_returns.index)


def make_ff_16_factors(group_returns):
    """对四项标签交叉得到的 16 个组合，按每个维度做两侧等权收益差。"""
    sixteen_groups = pd.MultiIndex.from_product(
        [('S', 'B'), ('L', 'H'), ('L', 'H'), ('L', 'H')], names=JOINT_GROUP_COLUMNS,
    )
    wide_returns = group_returns.pivot(
        index='date', columns=list(JOINT_GROUP_COLUMNS), values='portfolio_return'
    ).reindex(columns=sixteen_groups)
    factors = pd.DataFrame(index=wide_returns.index)
    for factor, dimension, long_group, short_group in (
        ('SMB', 'size_group', 'S', 'B'),
        ('HML', 'bm5_group_2', 'H', 'L'),
        ('RMW', 'op_group_2', 'H', 'L'),
        ('CMA', 'inv_group_2', 'L', 'H'),
    ):
        labels = wide_returns.columns.get_level_values(dimension)
        # 每侧等权平均固定八组，任一所需组合空缺时保留因子缺值。
        long_return = wide_returns.loc[:, labels == long_group].mean(axis=1, skipna=False)
        short_return = wide_returns.loc[:, labels == short_group].mean(axis=1, skipna=False)
        factors[factor] = long_return - short_return
    return factors


def market_weights(clean_quotes, previous_december, trading_day_numbers):
    """在通过基础资格的行情中查找前一开市日市值。"""
    cols = ['Stkcd', 'date', 'daily_float_cap', 'daily_total_cap']
    sample = pd.concat(
        [previous_december[cols], clean_quotes[cols]], ignore_index=True
    ).sort_values(['Stkcd', 'date'])
    stock = sample['Stkcd']
    number = sample['date'].map(trading_day_numbers)
    adjacent = stock.eq(stock.shift()) & number.diff().eq(1)
    sample['market_weight_date'] = sample['date'].shift().where(adjacent, sample['date'])
    for source, target in (('daily_float_cap', 'lag_float'), ('daily_total_cap', 'lag_total')):
        weight = sample[source]
        # 合格填充行可提供前日权重。缺相邻记录时取当天市值。
        sample[target] = weight.shift().where(adjacent, weight)
    return sample[['Stkcd', 'date', 'market_weight_date', 'lag_float', 'lag_total']]


def group_returns(rows, labels, dates, group_columns, weight_column, return_ok):
    """计算每组日收益及各道筛选后的人数，保留空组。"""
    keys = ['date', *group_columns]
    has_labels = rows['size_group'].notna()
    if group_columns:
        has_labels &= rows[group_columns].notna().all(axis=1)
    labeled = rows.loc[has_labels]
    observation = labeled[keys].copy()
    eligible = labeled['eligible']
    actual = eligible & labeled['Filling'].eq(0)
    usable = actual & return_ok.loc[labeled.index]
    weight = labeled[weight_column]
    valid = usable & np.isfinite(weight) & weight.gt(0)
    observation['eligible_n'] = eligible
    observation['actual_n'] = actual
    observation['return_n'] = usable
    observation['n_stocks'] = valid
    observation['sum_weight'] = weight.where(valid, 0.0)
    observation['weighted_return'] = (
        labeled['offer_return'].where(valid, 0.0) * observation['sum_weight']
    )
    grouped = observation.groupby(keys, observed=True).agg(
        quote_n=('eligible_n', 'size'),
        eligible_n=('eligible_n', 'sum'),
        actual_n=('actual_n', 'sum'),
        return_n=('return_n', 'sum'),
        n_stocks=('n_stocks', 'sum'),
        sum_weight=('sum_weight', 'sum'),
        weighted_return=('weighted_return', 'sum'),
    )
    if group_columns:
        expected = pd.MultiIndex.from_product(
            [dates, *[GROUP_LEVELS[column] for column in group_columns]], names=keys,
        )
    else:
        expected = pd.DatetimeIndex(dates, name='date')
    grouped = grouped.reindex(expected, fill_value=0)
    # 组合收益等于个股收益乘权重的合计除以有效权重合计。
    grouped['portfolio_return'] = grouped.pop('weighted_return').div(
        grouped['sum_weight'].where(grouped['sum_weight'].gt(0))
    )
    grouped['empty_group'] = grouped['n_stocks'].eq(0)
    grouped = grouped.reset_index()
    if group_columns:
        formation = labels.groupby(group_columns, observed=True).size().rename('formation_n')
        grouped = grouped.join(formation, on=group_columns, validate='many_to_one')
        grouped['formation_n'] = grouped['formation_n'].fillna(0).astype(int)
    else:
        grouped['formation_n'] = len(labels)
    # 取第一个筛到零的环节。完整人数链用于核对其它损失。
    grouped['empty_reason'] = np.select(
        [grouped[column].eq(0) for column in (
            'formation_n', 'quote_n', 'eligible_n', 'actual_n', 'return_n', 'n_stocks',
        )],
        ['形成期无组员', '组员当日无行情', '组员未通过当日基础资格',
         '通过资格的组员无真实交易', '交易组员无有效收益', '有收益的组员无有效权重'],
        default='',
    )
    return grouped


def calculate_holding_returns(daily_quotes, labels, risk_free_rates, preview=None):
    """用当期形成标签与当天资格计算市场及特征组合。"""
    dates = risk_free_rates.index
    formation_year = dates[0].year - int(dates[0].month < 7)
    rows = daily_quotes.merge(labels, on='Stkcd', how='left', validate='many_to_one')
    eligible = rows['eligible']
    # 市场和特征组合都要求当日合格且有当期规模标签。
    formed = eligible & rows['size_group'].notna()
    actual = formed & rows['Filling'].eq(0)
    market_return_ok = np.isfinite(rows['offer_return'])
    feature_return_ok = np.isfinite(rows['Dretwd']) & market_return_ok
    if preview is not None and preview['date'] in dates:
        preview['holding_quotes'] = rows.loc[rows['date'].eq(preview['date']), [
            'Stkcd', 'date', 'eligible', 'Filling', 'Dretwd', 'offer_return', *GROUP_LEVELS,
            'market_weight_date', 'lag_float', 'lag_total', *WEIGHTS.values(),
        ]]
    daily_counts = pd.DataFrame({
        'date': rows['date'],
        '行情股票数': 1,
        '基础资格股票数': eligible,
        '有形成标签股票数': formed,
        '真实交易股票数': actual,
        '市场有效收益股票数': actual & market_return_ok,
        '特征组合有效收益股票数': actual & feature_return_ok,
    })
    for column, levels in GROUP_LEVELS.items():
        if column == 'size_group':
            continue
        split_name = '二分' if len(levels) == 2 else '三分'
        title = FEATURE_NAMES[column.split('_')[0]]
        daily_counts[f'{title}{split_name}有标签且收益有效股票数'] = (
            actual & feature_return_ok & rows[column].notna()
        )
    daily_counts['四项标签齐全股票数'] = (
        actual & feature_return_ok & rows[list(JOINT_GROUP_COLUMNS)].notna().all(axis=1)
    )
    daily_counts = daily_counts.groupby('date').sum().reindex(dates, fill_value=0)
    daily_counts.insert(0, '换组年', formation_year)

    market = risk_free_rates.to_frame()
    factors = {key: [] for key in RESULT_KEYS}
    group_tables = []
    for weight_method, weight_column in WEIGHTS.items():
        weight_name = WEIGHT_NAMES[weight_method]
        market_weight = {1: 'lag_float', 2: 'lag_total'}[weight_method]
        grouped = group_returns(rows, labels, dates, [], market_weight, market_return_ok)
        market_groups = grouped.set_index('date')
        market[f'RiskPremium{weight_method}'] = market_groups['portfolio_return'] - risk_free_rates
        daily_counts[f'市场有效{weight_name}权重股票数'] = market_groups['n_stocks']
        group_tables.append(grouped.assign(
            method='共用市场', feature='市场风险溢价', weight=weight_name,
            affected_factors='RiskPremium',
        ))

        for method, suffix, features, spread_function in (
            (1, '', FEATURE_NAMES, make_ff_2x3_factors),
            (2, '_2', ('bm5', 'op', 'inv'), make_ff_2x2_factors),
        ):
            spread_parts = []
            for feature in features:
                group_column = f'{feature}_group{suffix}'
                grouped = group_returns(
                    rows, labels, dates, ['size_group', group_column], weight_column, feature_return_ok,
                )
                spread_parts.append(spread_function(grouped, feature))
                # 三分口径的中组只进入规模因子，其余组也进入对应特征因子。
                affected = f'SMB、{FEATURE_FACTORS[feature]}'
                grouped['affected_factors'] = np.where(grouped[group_column].eq('M'), 'SMB', affected)
                method_name = '三因子 2×3' if feature == 'bm3' else FIVE_FACTOR_METHODS[method]
                group_tables.append(
                    grouped.rename(columns={group_column: 'feature_group'}).assign(
                        method=method_name, feature=FEATURE_NAMES[feature], weight=weight_name,
                    )
                )
            spreads = pd.concat(spread_parts, axis=1)
            if method == 1:
                three_factors = spreads[['size_bm3', 'bm3']].rename(columns={'size_bm3': 'SMB', 'bm3': 'HML'})
                factors[(3, 0)].append(three_factors.add_suffix(str(weight_method)))
            five_factors = pd.DataFrame({
                'SMB': spreads[['size_bm5', 'size_op', 'size_inv']].mean(axis=1, skipna=False),
                'HML': spreads['bm5'], 'RMW': spreads['op'], 'CMA': -spreads['inv'],
            })
            factors[(5, method)].append(five_factors.add_suffix(str(weight_method)))

        joint = group_returns(
            rows, labels, dates, list(JOINT_GROUP_COLUMNS), weight_column, feature_return_ok,
        )
        joint_factors = make_ff_16_factors(joint)
        factors[(5, 3)].append(joint_factors.add_suffix(str(weight_method)))
        group_tables.append(joint.assign(
            method=FIVE_FACTOR_METHODS[3], feature='联合排序', weight=weight_name,
            affected_factors='SMB、HML、RMW、CMA',
        ))

    results = {
        key: market.join(pd.concat(parts, axis=1), validate='one_to_one').rename_axis('date').reset_index()
        for key, parts in factors.items()
    }
    groups = pd.concat(group_tables, ignore_index=True)
    groups.insert(1, 'formation_year', formation_year)
    groups = groups[[
        'date', 'formation_year', 'method', 'feature', 'weight', 'size_group', 'feature_group',
        *JOINT_GROUP_COLUMNS[1:], 'formation_n', 'quote_n', 'eligible_n', 'actual_n', 'return_n',
        'n_stocks', 'sum_weight', 'portfolio_return', 'empty_group', 'empty_reason', 'affected_factors',
    ]]
    return results, daily_counts.rename_axis('date').reset_index(), groups


def prepare_calendar(input_dir, rate_file, start, end):
    """取开市日、月末截面日期和逐日无风险利率。"""
    calendar = pd.read_csv(input_path(input_dir, 'CER_Cale.csv'), parse_dates=['Clddt'])
    trading_dates = calendar.loc[calendar['Markettype'].eq(1) & calendar['Statse'].eq('O'), 'Clddt']
    trading_dates = trading_dates.drop_duplicates().sort_values()
    trading_day_numbers = pd.Series(
        np.arange(len(trading_dates)), index=pd.DatetimeIndex(trading_dates)
    )
    month_ends = trading_dates.groupby([trading_dates.dt.year, trading_dates.dt.month]).max()
    requested_trading_dates = trading_dates.loc[trading_dates.between(start, end)]
    if requested_trading_dates.empty:
        raise ValueError('所选区间没有交易日')
    rate = pd.read_csv(rate_file, parse_dates=['ChangeDate']).sort_values('ChangeDate')
    rate = rate.loc[rate['ChangeDate'].le('2015-10-24'), ['ChangeDate', 'LumpFixed3Month']]
    rate = pd.merge_asof(
        requested_trading_dates.to_frame('date'), rate, left_on='date', right_on='ChangeDate'
    ).set_index('date')
    # 年利率按 365 天复利折为小数形式的日利率。
    risk_free_rates = np.expm1(np.log1p(rate['LumpFixed3Month'] / 100) / 365).rename('rf')
    invalid = ~np.isfinite(risk_free_rates)
    if invalid.any():
        raise ValueError(f'缺少有效的三个月定存基准利率，首个日期为 {risk_free_rates.index[invalid][0].date()}')
    return trading_day_numbers, month_ends, risk_free_rates


def load_companies(input_dir):
    return pd.read_csv(
        input_path(input_dir, 'TRD_Co.csv'), usecols=['Stkcd', 'Listdt', 'Ipoprc'],
        dtype={'Stkcd': 'int32'}, parse_dates=['Listdt'],
    ).drop_duplicates('Stkcd').set_index('Stkcd')


def holding_formation_years(risk_free_rates):
    dates = risk_free_rates.index
    # 一至六月沿用上一轮标签，七至十二月使用当年六月标签。
    return set(dates.year - (dates.month < 7).astype(int))


def required_sample_dates(month_ends, risk_free_rates):
    formation_dates = [
        date for year in holding_formation_years(risk_free_rates)
        for date in (month_ends.at[(year - 1, 12)], month_ends.at[(year, 6)])
    ]
    return risk_free_rates.index.union(pd.DatetimeIndex(formation_dates))


def prepare_years(daily_years, base_sample, month_ends, risk_free_rates, financials, shares,
                  preview=None):
    """逐年标记行情资格并形成六月标签，保存当年日度计算需要的截面。"""
    formation_years = holding_formation_years(risk_free_rates)
    previous_december = latest_trades = prior_labels = None
    previous_year = None
    for quote_year, daily_quotes in daily_years:
        if previous_year is not None and quote_year != previous_year + 1:
            raise ValueError(f'原始行情缺少 {previous_year + 1} 年或年份顺序重复')
        sample_keys = base_sample.get(quote_year)
        quote_keys = pd.MultiIndex.from_frame(daily_quotes[['Stkcd', 'date']])
        daily_quotes['eligible'] = False if sample_keys is None else quote_keys.isin(sample_keys)
        year_rates = risk_free_rates.loc[risk_free_rates.index.year == quote_year]
        raw_dates = pd.DatetimeIndex(daily_quotes['date'].unique())
        missing_dates = year_rates.index.difference(raw_dates)
        if not missing_dates.empty:
            raise ValueError(f'原始行情缺少 {len(missing_dates)} 个请求交易日，首个为 {missing_dates[0].date()}')

        formation_counts = None
        current_labels = None
        if quote_year in formation_years:
            june_end = month_ends.at[(quote_year, 6)]
            december_end = month_ends.at[(quote_year - 1, 12)]
            june_quotes = daily_quotes.loc[daily_quotes['date'].eq(june_end)]
            if june_quotes.empty:
                raise ValueError(f'原始行情缺少六月换组日 {june_end.date()}')
            if previous_december is None or previous_december.empty:
                raise ValueError(f'原始行情缺少上年末取值日 {december_end.date()}')
            reports = financials.loc[financials['year'].eq(quote_year - 1)]
            formation_preview = None
            if preview is not None and quote_year == preview['formation_year']:
                formation_preview = preview
            current_labels, formation_counts = form_portfolios(
                june_quotes, previous_december, reports, shares,
                june_end, december_end, latest_trades, formation_preview,
            )

        if not year_rates.empty or formation_counts is not None:
            yield (
                quote_year, formation_counts, daily_quotes, previous_december,
                year_rates, prior_labels, current_labels,
            )

        december_end = month_ends.get((quote_year, 12), pd.NaT)
        previous_december = daily_quotes.loc[daily_quotes['date'].eq(december_end)]
        if not previous_december.empty:
            latest_trades = last_actual_trades(latest_trades, daily_quotes, december_end)
        # 当前形成的标签在下一年上半年继续使用。
        prior_labels = current_labels
        previous_year = quote_year


def calculate_year(year_data, trading_day_numbers, preview=None):
    """匹配前日权重，再按持有期标签计算上下半年的日度因子。"""
    (
        quote_year, formation_counts, daily_quotes, previous_december,
        year_rates, prior_labels, current_labels,
    ) = year_data
    half_results = []
    if year_rates.empty:
        return formation_counts, half_results

    print(f'计算 {quote_year} 年日度因子', flush=True)
    clean_quotes = daily_quotes.loc[daily_quotes['eligible']]
    if previous_december is None:
        raise ValueError(f'缺少 {quote_year - 1} 年末行情，无法计算跨年市场权重')
    clean_december = previous_december.loc[previous_december['eligible']]
    weights = market_weights(clean_quotes, clean_december, trading_day_numbers)
    weights = weights.loc[weights['date'].isin(year_rates.index)]
    selected_quotes = daily_quotes.loc[daily_quotes['date'].isin(year_rates.index)].merge(
        weights, on=['Stkcd', 'date'], how='left', validate='one_to_one',
    )
    for second_half, labels in ((False, prior_labels), (True, current_labels)):
        half_rates = year_rates.loc[(year_rates.index.month >= 7) == second_half]
        if half_rates.empty:
            continue
        if labels is None:
            raise ValueError(f'{half_rates.index[0].date()} 缺少对应六月形成标签')
        quotes = selected_quotes.loc[selected_quotes['date'].isin(half_rates.index)]
        half_results.append(calculate_holding_returns(quotes, labels, half_rates, preview))
    return formation_counts, half_results


def collect_results(years, requested_dates):
    factor_parts = {key: [] for key in RESULT_KEYS}
    formation_parts, daily_parts, group_parts = [], [], []
    for formation_counts, half_results in years:
        if formation_counts is not None:
            formation_parts.append(formation_counts)
        for half_factors, daily_counts, group_table in half_results:
            for key, table in half_factors.items():
                factor_parts[key].append(table)
            daily_parts.append(daily_counts)
            group_parts.append(group_table)
    covered_dates = pd.DatetimeIndex(
        pd.concat([table['date'] for table in daily_parts], ignore_index=True)
        if daily_parts else [],
    )
    missing = requested_dates.difference(covered_dates)
    if not missing.empty:
        raise ValueError(f'原始行情缺少 {len(missing)} 个请求交易日，首个为 {missing[0].date()}')
    results = {}
    for (model, method), parts in factor_parts.items():
        columns = ['date', 'rf', *factor_return_columns(model)]
        results[(model, method)] = pd.concat(parts, ignore_index=True)[columns].sort_values(
            'date', ignore_index=True,
        )
    return (
        results,
        pd.concat(formation_parts, ignore_index=True),
        pd.concat(daily_parts, ignore_index=True),
        pd.concat(group_parts, ignore_index=True),
    )


def build_argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--input-dir', type=Path, default=INPUT_DIR, help='国泰安原始数据目录')
    parser.add_argument('--rate-file', type=Path, default=RATE_FILE, help='三个月定存基准利率文件')
    parser.add_argument('--start', type=pd.Timestamp, default=START, help='起始日期，默认 2000-01-01')
    parser.add_argument('--end', type=pd.Timestamp, default=END, help='终止日期，默认 2026-08-19')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR, help='因子结果保存目录')
    return parser


def validate_configuration(input_dir, rate_file, start, end):
    if not START <= start <= end <= END:
        raise ValueError('日期须在 2000-01-01 至 2026-08-19 之间，且起始日期不能晚于终止日期')
    if not input_dir.is_dir():
        raise ValueError(f'找不到国泰安原始数据目录 {input_dir}')
    if not rate_file.is_file():
        raise ValueError(f'找不到基准利率表 {rate_file}，请指定利率文件路径')
    if not BASE_SAMPLE_FILE.is_file():
        raise ValueError(f'找不到基础样本索引 {BASE_SAMPLE_FILE}')


def check_output_paths(output_dir):
    for filename in (*OUTPUT_NAMES.values(), *DIAGNOSTIC_NAMES):
        path = output_dir / filename
        if path.exists():
            raise ValueError(f'输出文件已存在，请使用不同的保存目录。{path}')


def save_results(output_dir, results, formation_counts, daily_counts, group_diagnostics):
    """保存四张日度因子表和三张诊断表。因子收益和利率为小数。"""
    check_output_paths(output_dir)
    tables = {filename: results[key] for key, filename in OUTPUT_NAMES.items()}
    tables.update(zip(DIAGNOSTIC_NAMES, (formation_counts, daily_counts, group_diagnostics)))
    output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for filename, table in tables.items():
            path = output_dir / filename
            with path.open('x', encoding='utf-8-sig', newline='') as file:
                created.append(path)
                table.to_csv(file, index=False, date_format='%Y-%m-%d')
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    for path in created:
        print(f'已保存 {path}')


def show_stock_rows(title, table, stock_code):
    """展示对应阶段的股票明细，保留表中的原始计算列。"""
    rows = table.head(5) if stock_code is None else table.loc[table['Stkcd'].eq(stock_code)]
    print(f'\n{title}')
    print('该阶段无对应记录' if rows.empty else rows.to_string(index=False))


# %% 02. 读取交易日历、无风险利率、基础索引和原始资料
if running_as_script:
    parser = build_argument_parser(__doc__)
    parser.add_argument('--preview-date', type=pd.Timestamp, help='要追踪的交易日')
    parser.add_argument('--preview-stock-code', help='要追踪的股票代码，例如 000002')
    args = parser.parse_args()
    input_dir, rate_file, output_dir = args.input_dir, args.rate_file, args.output_dir
    sample_start, sample_end = args.start, args.end
    preview_date, preview_stock_code = args.preview_date, args.preview_stock_code

validate_configuration(input_dir, rate_file, sample_start, sample_end)
if running_as_script:
    check_output_paths(output_dir)
trading_day_numbers, month_ends, risk_free_rates = prepare_calendar(
    input_dir, rate_file, sample_start, sample_end,
)
trace_date = risk_free_rates.index[0] if preview_date is None else pd.Timestamp(preview_date)
if trace_date not in risk_free_rates.index:
    raise ValueError('预览日期须为计算区间内的开市日')
trace_formation_year = trace_date.year - int(trace_date.month < 7)
trace_stock = None
if preview_stock_code is not None:
    stock_text = str(preview_stock_code).strip()
    if re.fullmatch(r'[0-9]{1,6}', stock_text) is None:
        raise ValueError('预览股票代码须为一至六位数字，例如 000002')
    trace_stock = int(stock_text)
    print(f'追踪股票 {trace_stock:06d}')

preview = {'date': trace_date, 'formation_year': trace_formation_year}
print(f'预览 {trace_date.date()}，使用 {trace_formation_year} 年六月换组')
print(f'当天无风险利率 {risk_free_rates.at[trace_date]:.8f}')

required_dates = required_sample_dates(month_ends, risk_free_rates)
base_sample = load_base_sample(BASE_SAMPLE_FILE, required_dates, sample_end.year)
financials = load_financials(input_dir)
shares = load_share_structure(input_dir)
public_offerings = load_public_offerings(input_dir)
companies = load_companies(input_dir)

# %% 03. 查看上年末基础筛选、有效财务特征与六月换组
daily_years = read_daily_years(
    input_dir, sample_end.year, trading_day_numbers.index, shares, companies, public_offerings,
)
prepared_years = prepare_years(
    daily_years, base_sample, month_ends, risk_free_rates, financials, shares, preview,
)
year_results = []
# 顺序读取行情。到达预览换组年时先暂停，保留该年的日度计算输入。
for formation_year_data in prepared_years:
    if formation_year_data[0] == trace_formation_year:
        break
    year_results.append(calculate_year(formation_year_data, trading_day_numbers))
else:
    raise ValueError(f'原始行情缺少预览对应的 {trace_formation_year} 年六月换组')

print('\n上年末及六月换组的逐步股票数')
print(preview['formation_counts'].to_string(index=False))
show_stock_rows('上年末原始行情及基础资格', preview['december_quotes'], trace_stock)
show_stock_rows(
    '对应财年的账面权益、营业利润和投资增长',
    financials.loc[financials['year'].eq(trace_formation_year - 1)], trace_stock,
)
show_stock_rows('上年末合格股票的市值、可用财务特征与分组', preview['december_features'], trace_stock)
show_stock_rows('六月末原始行情、基础资格与换组市值', preview['june_quotes'], trace_stock)
show_stock_rows('两期都合格且有规模标签的换组股票', preview['labels'], trace_stock)

# %% 04. 查看指定日的资格、收益、权重、组合与因子
# 一至六月的预览日落在换组年的下一年，七至十二月落在换组当年。
for preview_year_data in chain((formation_year_data,), prepared_years):
    year_result = calculate_year(preview_year_data, trading_day_numbers, preview)
    year_results.append(year_result)
    if preview_year_data[0] == trace_date.year:
        break
else:
    raise ValueError(f'原始行情缺少预览交易日 {trace_date.date()}')
del formation_year_data, preview_year_data

show_stock_rows('指定日行情、资格、当期标签及两套市值权重', preview['holding_quotes'], trace_stock)
for half_factors, half_counts, half_groups in year_result[1]:
    target_counts = half_counts.loc[half_counts['date'].eq(trace_date)]
    if not target_counts.empty:
        break

print('\n指定日逐步筛选后的股票数')
print(target_counts.set_index('date').T.to_string())

target_groups = half_groups.loc[half_groups['date'].eq(trace_date)].rename(columns={
    'method': '分组口径', 'feature': '排序特征', 'weight': '加权口径',
    'size_group': '规模组', 'feature_group': '特征组',
    'bm5_group_2': '价值组', 'op_group_2': '盈利组', 'inv_group_2': '投资组',
    'formation_n': '形成期组员数', 'quote_n': '当日有行情数', 'eligible_n': '当日合格数',
    'actual_n': '真实交易数', 'return_n': '有效收益数', 'n_stocks': '有效股票数',
    'sum_weight': '权重合计', 'portfolio_return': '组合收益', 'empty_group': '是否空组',
    'empty_reason': '空组原因', 'affected_factors': '涉及因子',
})
print('\n指定日完整组合表')
print(target_groups.drop(columns=['date', 'formation_year']).to_string(index=False, na_rep=''))
print(f'\n指定日空组数 {target_groups["是否空组"].sum()}')
for key, target_factors in half_factors.items():
    print(f'\n{OUTPUT_NAMES[key]} 中的指定日因子')
    print(target_factors.loc[target_factors['date'].eq(trace_date)].to_string(index=False))

# %% 05. 计算其余年份，合并四张因子表和三张诊断表
results, formation_counts, daily_counts, group_diagnostics = collect_results(
    chain(
        year_results,
        (calculate_year(year_data, trading_day_numbers) for year_data in prepared_years),
    ),
    risk_free_rates.index,
)

# %% 06. 保存四张因子表和三张诊断表
save_results(output_dir, results, formation_counts, daily_counts, group_diagnostics)
