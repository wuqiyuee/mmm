"""复刻沪深日度三因子和五因子。五因子按国泰安三种组合方式分别计算。"""

from pathlib import Path
import argparse
import re
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]

INPUT_DIR = ROOT / 'input/CSMAR'
OUTPUT_DIR = ROOT / '中间结果/02_变量构造结果/因子调整收益率/日度因子'
OUTPUT_FILES = {
    (3, 0): OUTPUT_DIR / '日度三因子.csv',
    (5, 1): OUTPUT_DIR / '日度五因子.csv',
    (5, 2): OUTPUT_DIR / '日度五因子_2x2.csv',
    (5, 3): OUTPUT_DIR / '日度五因子_2x2x2x2.csv',
}
RATE_FILE = (
    Path.home() / 'Desktop/课程学习/研一/研一下/FF-3/input'
    / '金融机构人民币存贷款基准利率调整表（1952-09-15至2025-05-20）/MBK_FINRMBDEPOSITLOAND.csv'
)
START = pd.Timestamp('2000-01-01')
END = pd.Timestamp('2026-08-19')
MAIN_END = pd.Timestamp('2025-12-31')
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
INDUSTRY_DATES = (
    ('P0201', pd.Timestamp.min, pd.Timestamp('2012-10-26')),
    ('P0207', pd.Timestamp('2012-10-26'), pd.Timestamp('2023-05-01')),
    ('P0221', pd.Timestamp('2023-05-01'), pd.Timestamp.max),
)


def input_path(folder, filename):
    matches = sorted(folder.glob(f'*/{filename}'))
    if len(matches) != 1:
        raise ValueError(f'{folder} 应有一份 {filename}，找到 {len(matches)} 份')
    return matches[0]


def factor_return_columns(model):
    """按正式输出顺序返回指定模型的因子收益列名。"""
    return [f'{factor}{weight}' for factor in FACTORS[model] for weight in WEIGHTS]


def load_industry(input_dir):
    industry = pd.read_csv( # 读取并重命名四个变量
        input_path(input_dir, 'STK_INDUSTRYCLASS.csv'),
        usecols=['Symbol', 'IndustryClassificationID', 'ImplementDate', 'IndustryCode'],
        dtype=str,
    ).rename(columns={
        'Symbol': 'Stkcd', 'IndustryClassificationID': 'standard', 'ImplementDate': 'date',
    })
    industry['date'] = pd.to_datetime(industry['date'], errors='coerce')# 将行业分类生效日期转换为日期类型
    industry = industry.dropna(subset=['Stkcd', 'date', 'IndustryCode']).copy()
    industry['Stkcd'] = industry['Stkcd'].astype('int32')
    industry['finance'] = industry['IndustryCode'].str[0].eq(# 识别金融行业
        industry['standard'].map({'P0201': 'I', 'P0207': 'J', 'P0221': 'J'})
    )
    return {
        key: group[['date', 'Stkcd', 'finance']].sort_values('date').reset_index(drop=True)
        for key, group in industry.groupby('standard')
    }


def load_financials(input_dir):
    """只取年末合并报表，按实际公告日期保留分组时已经可用的年报。"""
    balance_items = {
        'A003000000': 'equity', 'A002208000': 'tax_liability',
        'A001222000': 'tax_asset', 'A003112101': 'preferred_stock',
        'A001000000': 'assets',
    }# 资产负债表项目
    income_items = {
        'B001101000': 'revenue', 'B001201000': 'cost',
        'B001209000': 'selling_expense', 'B001210000': 'admin_expense',
    }# 利润表项目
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
        )# 读取
        keep = table['Accper'].str.fullmatch(r'\d{4}-12-31', na=False) & table[filter_col].eq(filter_value)# 筛选出年末合并报表
        table = table.loc[keep].copy()
        table['year'] = table['Accper'].str[:4].astype(int)# 提取会计年度
        tables.append(table.rename(columns=columns)[[*keys, *columns.values()]])# 变量重命名并选择需要保留的列

    balance, income, reports = tables # 给三张表命名
    # 圣方科技年报确认 2009、2010 年无营业收支，补回导出表中的空值。
    # https://static.cninfo.com.cn/finalpage/2011-01-08/58879029.PDF#page=28
    no_operations = income['Stkcd'].eq(620) & income['year'].isin((2009, 2010))
    income.loc[no_operations, ['revenue', 'cost']] = (
        income.loc[no_operations, ['revenue', 'cost']].fillna(0)
    )
    income['has_income_statement'] = True # 标记利润表是否存在
    reports['announced'] = pd.to_datetime(reports['announced'], format='%Y-%m-%d', errors='coerce')
    previous = balance[[*keys, 'assets']].rename(columns={'assets': 'previous_assets'}).copy() # * 是 Python 中的解包运算符（Unpacking Operator），作用是将列表中的元素逐个展开
    previous['year'] += 1
    data = balance.merge(previous, on=keys, how='left', validate='one_to_one') # 资产负债表合并上一年度总资产
    data = data.merge(income, on=keys, how='left', validate='one_to_one')# 资产负债表合并利润表
    data = data.merge(reports, on=keys, how='left', validate='one_to_one')
    data['book'] = (
        data['equity'] + data['tax_liability'].fillna(0)
        - data['tax_asset'].fillna(0) - data['preferred_stock'].fillna(0)
    )# 构建账面权益 BE = 所有者权益+递延所得税负债-递延所得税资产-优先股
    # 经验复现口径不另扣利息。营收和成本必须有值，两项费用缺失按零处理。
    data['operating_profit'] = (
        data['revenue'] - data['cost']
        - data['selling_expense'].fillna(0) - data['admin_expense'].fillna(0)
    )# 构建营业利润 = 营业收入-营业成本-销售费用-管理费用
    data['blank_financial_profit'] = (
        data['has_income_statement'].eq(True)
        & data[list(income_items.values())].isna().all(axis=1)
        & data['book'].gt(0)
    )# 识别利润科目全部缺失的样本：该公司存在利润表记录、但利润表中所有利润科目均缺失，且账面权益大于零
    data['inv'] = (
        data['assets'].where(data['assets'].gt(0))
        .div(data['previous_assets'].where(data['previous_assets'].gt(0))) - 1
    )# 构建投资增长率 inv = 当年总资产/上一年总资产-1，这里要求当年资产和上一年资产均为正，才计算投资增长率。
    return data[['Stkcd', 'year', 'announced', 'book', 'operating_profit', 'blank_financial_profit', 'inv']]# 返回处理好的财务数据


def load_share_structure(input_dir):
    paths = sorted((input_dir / '专题研究系列-事件研究').glob('*/ER_Structure.csv'))# 寻找股本结构数据文件
    if len(paths) != 1:
        raise ValueError(f'股本变动事件表应有一份，实际找到 {len(paths)} 份')
    shares = pd.read_csv(# 读取股本结构数据，读取六个变量，并完成列名重命名。
        paths[0],
        usecols=['Symbol', 'ChangeDate', 'DeclareDate', 'TradableSharesB',
                 'TradableSharesH', 'TradeSharesTotal'],
        dtype={'Symbol': 'int32'},
    ).rename(columns={'Symbol': 'Stkcd', 'ChangeDate': 'date'})
    for col in ('date', 'DeclareDate'):# 转换日期格式
        shares[col] = pd.to_datetime(shares[col], format='%Y-%m-%d', errors='coerce')
    shares['has_b_shares'] = shares['TradableSharesB'].gt(0) # 判断是否存在 B 股
    shares['cross_listed'] = shares['has_b_shares'] | shares['TradableSharesH'].gt(0) # 判断是否跨市场上市，只要存在 B 股或者 H 股，就将 cross_listed 标记为 True
    return shares.dropna(subset=['date']).sort_values('date', kind='stable') # 删除日期缺失值并排序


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


def mark_financials(rows, industry):
    """用相应日期生效的行业记录判断金融股，匹配不到时按当前复现规则保留。"""
    matches = []
    for standard, begin, end in INDUSTRY_DATES:
        sample = rows.loc[rows['date'].ge(begin) & rows['date'].lt(end), ['Stkcd', 'date']]
        if not sample.empty:
            sample = sample.rename_axis('row').reset_index().sort_values('date')
            matched = pd.merge_asof(sample, industry[standard], on='date', by='Stkcd')
            matches.append(matched.set_index('row')['finance'])
    if not matches:
        return pd.Series(False, index=rows.index)
    financial = pd.concat(matches).reindex(rows.index).eq(True)
    # 中航投资恢复上市时已经营金融业务，原行业表到 2013-04-01 才标为金融。
    # https://static.cninfo.com.cn/finalpage/2012-08-23/61464936.PDF#page=11
    finance_after_restructuring = (
        rows['Stkcd'].eq(600705)
        & rows['date'].ge('2012-08-30')
        & rows['date'].lt('2013-04-01')
    )
    return financial | finance_after_restructuring


def read_daily_years(input_dir, end_year, trading_days, shares, companies, public_offerings):
    """按原始下载分卷读取。保留停牌填充行供月底和市场权重计算。"""
    directory = input_dir / '个股日度收益率（升级测试）1995-01-01至2026'
    columns = [
        'Stkcd', 'Trddt', 'Markettype', 'Filling', 'Dretwd', 'Clsprc', 'PreClosePrice',
        *CAP_COLUMNS,
    ]
    types = {'Stkcd': 'int32', 'Markettype': 'int16', 'Filling': 'int8'}
    flags = shares[['Stkcd', 'date', 'has_b_shares', 'cross_listed']]# 提取股本结构标记
    for folder in sorted(directory.iterdir()):# 遍历目录下的直接子项、将这些路径排序，每次取出一个路径进行处理
        years = re.findall(r'\d{4}', folder.name)# 提取文件夹中的年份
        if not years or int(years[0]) > end_year or int(years[-1]) < 1998:# 如果文件夹名中没有年份，或者文件夹中的年份范围不在 1998 到 end_year 之间，则跳过该文件夹
            continue# 判断是否跳过当前文件夹
        chunks = []# 创建空列表，用于存储当前文件夹中经过筛选的各个数据块
        for file in sorted(folder.glob('TRDNEW_Dalyr*.csv')):# 遍历 CSV 文件
            for chunk in pd.read_csv(file, usecols=columns, dtype=types, chunksize=400_000):# 分块读取数据
                year = chunk['Trddt'].str[:4].astype('int16') # 提取年份
                keep = year.between(1998, end_year) & chunk['Markettype'].isin(MARKETS)
                if keep.any():# 判断是否存在符合条件的数据
                    chunks.append(chunk.loc[keep].assign(year=year[keep]))# 将筛选后的数据添加到列表
        if not chunks:
            continue
        data = pd.concat(chunks, ignore_index=True)# 纵向拼接
        del chunks
        for year, part in data.groupby('year', sort=True):
            daily_quotes = part.rename(columns={'Trddt': 'date'}).drop(columns='year')
            daily_quotes['date'] = pd.to_datetime(daily_quotes['date'], format='%Y-%m-%d')
            daily_quotes = daily_quotes.loc[daily_quotes['date'].isin(trading_days)]# 保留正式交易日的数据
            daily_quotes = daily_quotes.sort_values('date').reset_index(drop=True)
            if daily_quotes.duplicated(['Stkcd', 'date']).any():
                raise ValueError(f'{year} 年个股行情存在重复的股票和交易日')
            daily_quotes = pd.merge_asof(daily_quotes, flags, on='date', by='Stkcd')# 匹配股本结构变动数据
            # 有 B 股时用分别计价的总市值，缺失时用原总市值。
            daily_quotes['daily_total_cap'] = daily_quotes['Dsmvtl3'].where(
                daily_quotes['has_b_shares'].eq(True), daily_quotes['Dsmvtl2']
            )# 构建日度总市值
            daily_quotes['daily_total_cap'] = daily_quotes['daily_total_cap'].fillna(daily_quotes['Dsmvtl2'])
            daily_quotes['daily_float_cap'] = daily_quotes['Dsmvosd'] + (# 构建日度流通市值
                daily_quotes['daily_total_cap'] - daily_quotes['Dsmvtll']
            ).clip(lower=0)# 即在原始流通市值的基础上，补充调整后总市值与旧口径总市值之间的正向差额。
            issue_price = daily_quotes['Stkcd'].map(companies['Ipoprc'])# 匹配股票发行价格，.map() 会拿第一个 Series 的数值，去寻找第二个 Series 的索引。
            listed_today = daily_quotes['date'].eq( # 判断是否为上市首日
                daily_quotes['Stkcd'].map(companies['Listdt']) 
            ) & issue_price.gt(0)
            daily_quotes['offer_return'] = daily_quotes['Dretwd'].where(
                ~listed_today, daily_quotes['Clsprc'].div(issue_price) - 1
            )# 分情况计算收益率
            # 公开增发上市首日按前一交易日收盘价计算收益，与国泰安日收益率的处理一致。
            offering_listed_today = pd.MultiIndex.from_frame(
                daily_quotes[['Stkcd', 'date']]
            ).isin(
                pd.MultiIndex.from_frame(public_offerings[['Stkcd', 'ListedDate']])
            )
            daily_quotes['offer_return'] = daily_quotes['offer_return'].where(
                ~offering_listed_today,
                daily_quotes['Clsprc'].div(daily_quotes['PreClosePrice']) - 1,
            )
            yield int(year), daily_quotes # yield：返回当前一批结果，暂时暂停函数，之后还可以从暂停的位置继续执行，返回的是一个包含两个元素的元组；


def last_actual_trades(previous, daily_quotes, cutoff):
    cols = ['Stkcd', 'date', 'daily_float_cap']
    sample = daily_quotes.loc[daily_quotes['Filling'].eq(0) & daily_quotes['date'].le(cutoff), cols]
    if previous is not None:
        sample = pd.concat([previous.reset_index(), sample], ignore_index=True)
    return sample.sort_values('date').drop_duplicates('Stkcd', keep='last').set_index('Stkcd')


def form_portfolios(
    june_quotes, december_quotes, annual_reports, shares, industry,
    trading_day_numbers, june_end, december_end, latest_december_trades,
):
    """六月规模组和十二月特征组分别划分，再按证券代码取交集。"""
    june_members = june_quotes.loc[june_quotes['daily_float_cap'].gt(0)].set_index('Stkcd').copy() # 构建6月规模分组样本
    december_features = december_quotes.set_index('Stkcd').copy()
    june_members['float_cap'] = june_members['daily_float_cap']# 准备组合权重
    june_members['total_cap'] = june_members['daily_total_cap']

    december_features['value_cap3'] = december_features['daily_float_cap']# 构建账面市值比分母
    # 五因子对有年末股本明细的跨市场上市公司使用流通股数乘年末收盘价。
    year_end = pd.Timestamp(june_end.year - 1, 12, 31) #构建上一年度的自然年末
    year_end_shares = shares.loc[# 提取年末股本结构
        shares['date'].eq(year_end) & shares['DeclareDate'].le(june_end)
    ].set_index('Stkcd').reindex(december_features.index)# 利用两张表的股票代码索引进行对齐
    cross_listed = december_features['cross_listed'].eq(True) | year_end_shares['cross_listed'].eq(True)# 识别跨市场上市公司
    shares_count = year_end_shares['TradeSharesTotal'] # 提取流通股数
    exact = shares_count.where(cross_listed & shares_count.gt(0)) * december_features['Clsprc'] / 1000 # 重新计算跨市场上市股票的流通市值
    december_features['value_cap5'] = exact.fillna(december_features['daily_float_cap'])

    # 年末停牌填充且有有效的最近成交市值时，三因子和五因子均替换。
    actual = latest_december_trades.reindex(december_features.index) #匹配最近一次实际交易记录
    gap = trading_day_numbers.at[december_end] - actual['date'].map(trading_day_numbers) #计算交易日间隔
    use_actual = december_features['Filling'].eq(1) & gap.ge(0) & actual['daily_float_cap'].notna()
    for col in ('value_cap3', 'value_cap5'):
        december_features[col] = december_features[col].mask(use_actual, actual['daily_float_cap'])

    june_main = june_members['Markettype'].isin(MAIN_BOARD)
    december_main = december_features['Markettype'].isin(MAIN_BOARD)
    if june_end < SME_MERGER:
        # 两套断点都按六月换组时的板块状态选主板。中小板股票仍能入组。
        june_main &= ~june_members.index.to_series().between(2000, 3999)# .between(2000, 3999)用于识别原中小板代码范围的规则，&=更新主板标记
        december_main &= ~december_features.index.to_series().between(2000, 3999)
    median = june_members.loc[june_main, 'float_cap'].median() # 计算规模分组断点
    if pd.isna(median):
        raise ValueError(f'{june_end.date()} 没有可用于规模断点的主板市值')
    june_members['size_group'] = np.where(june_members['float_cap'].ge(median), 'B', 'S')

    # 六月断点是交易日，非交易日公告映射到下一交易日后，此处的筛选结果相同。
    available_reports = annual_reports.loc[annual_reports['announced'].le(june_end)].copy() #筛选组合形成时可获得的年报
    is_financial = mark_financials(available_reports.assign(date=december_end), industry) # 临时增加一列 date，assign() 返回一张新的 DataFrame，并不会直接修改原来的 available_reports
    before_change = june_end.year < PROFIT_CHANGE.year # 构建盈利能力指标 OP
    book = available_reports['book']
    profit_equity = book.where(book.ne(0) if before_change else book.gt(0))
    profitability = available_reports['operating_profit'].div(profit_equity)
    # 2023 年换组起，四项利润科目全空的正权益金融股以零作为排序值。
    if before_change:
        available_reports['op'] = profitability.mask(is_financial)
    else:
        available_reports['op'] = profitability.mask(
            is_financial & available_reports['blank_financial_profit'], 0
        )
    december_features = december_features.join(
        available_reports.set_index('Stkcd')[['book', 'op', 'inv']], validate='one_to_one'
    )
    for feature_name, cap in (('bm3', 'value_cap3'), ('bm5', 'value_cap5')):
        december_features[feature_name] = december_features['book'].where(december_features['book'].gt(0)).div(
            december_features[cap].where(december_features[cap].gt(0)) * 1000
        )
    # 保留排序数值，分组标签写入独立的列。
    feature_columns = ('bm3', 'bm5', 'op', 'inv') # 定义需要进行特征排序分组的变量名称
    feature_group_columns = [f'{name}_group' for name in feature_columns]
    for feature_name in feature_columns:
        group_column = f'{feature_name}_group'
        values = december_features[feature_name]
        low, high = values.loc[december_main].quantile([0.30, 0.70])
        december_features[group_column] = pd.Series( # 正式赋予分组标签
            np.select([values.ge(high), values.lt(low), values.notna() & pd.notna(low)],
                      ['H', 'L', 'M'], default=''), index=values.index,
        ).replace('', np.nan)

    # 两种新增口径共用独立二分标签。主板各特征中位数为首轮复刻设定。
    for feature_name in ('bm5', 'op', 'inv'):
        group_column = f'{feature_name}_group_2'
        values = december_features[feature_name]
        midpoint = values.loc[december_main].median()
        december_features[group_column] = pd.Series(
            np.select([values.ge(midpoint), values.lt(midpoint)], ['H', 'L'], default=''),
            index=values.index,
        ).replace('', np.nan)
        feature_group_columns.append(group_column)

    return june_members[['size_group', *WEIGHTS.values()]].join( # 合并规模分组和特征分组
        december_features[feature_group_columns], how='inner'
    ).reset_index()


def weighted_mean_by_group(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    return_col: str,
    weight_col: str,
    value_name: str,
) -> pd.DataFrame:
    """Calculate value-weighted returns by group.

    Missing returns and non-positive weights are excluded from both numerator
    and denominator.
    """
    cols = list(group_cols) + [return_col, weight_col]
    tmp = df.loc[:, cols].copy()
    tmp[return_col] = pd.to_numeric(tmp[return_col], errors="coerce")
    tmp[weight_col] = pd.to_numeric(tmp[weight_col], errors="coerce")

    valid = tmp[return_col].notna() & tmp[weight_col].notna() & tmp[weight_col].gt(0)
    tmp = tmp.loc[valid].copy()

    if tmp.empty:
        return pd.DataFrame(columns=list(group_cols) + [value_name, "n_stocks", "sum_weight"])

    tmp["_weighted_ret"] = tmp[return_col] * tmp[weight_col]
    out = (
        tmp.groupby(list(group_cols), observed=True, dropna=False)
        .agg(
            sum_weighted_ret=("_weighted_ret", "sum"),
            sum_weight=(weight_col, "sum"),
            n_stocks=(return_col, "count"),
        )
        .reset_index()
    )
    out[value_name] = out["sum_weighted_ret"] / out["sum_weight"] # 计算市场收益率
    return out.loc[:, list(group_cols) + [value_name, "n_stocks", "sum_weight"]]


def make_ff_2x3_factors(group_returns: pd.DataFrame, feature_name: str) -> pd.DataFrame:
    """由六组收益计算规模收益差和特征收益差。"""
    wide_returns = group_returns.pivot_table( # 将长表转换为宽表
        index='date',
        columns=['size_group', f'{feature_name}_group'],
        values='portfolio_return',
        aggfunc='first',
    )
    # 保证六个组合都存在
    required_groups = (('S', 'L'), ('S', 'M'), ('S', 'H'), ('B', 'L'), ('B', 'M'), ('B', 'H'))
    for group_key in required_groups:
        if group_key not in wide_returns.columns:
            wide_returns[group_key] = pd.NA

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
        # 每侧固定八个组合。首轮按必需组合缺失则因子缺失处理。
        long_return = wide_returns.loc[:, labels == long_group].mean(axis=1, skipna=False)
        short_return = wide_returns.loc[:, labels == short_group].mean(axis=1, skipna=False)
        factors[factor] = long_return - short_return
    return factors


def market_returns(daily_quotes, previous_december_quotes, trading_day_numbers, risk_free_rates):
    cols = ['Stkcd', 'date', 'Filling', 'offer_return', 'daily_float_cap', 'daily_total_cap']
    sample = pd.concat(# 拼接上年年末的行情，拼接1999年末行情，主要是为了解决2000年第一个交易日缺少上一交易日市值的问题。
        [previous_december_quotes[cols], daily_quotes[cols]], ignore_index=True
    ).sort_values(['Stkcd', 'date'])
    stock = sample['Stkcd']
    number = sample['date'].map(trading_day_numbers)
    adjacent = stock.eq(stock.shift()) & number.diff().eq(1) # 判断相邻交易日
    for source, target in (('daily_float_cap', 'lag_float'), ('daily_total_cap', 'lag_total')):
        weight = sample[source]
        # 上一开市日的市值可来自停牌填充。新上市等无前日记录时用当日市值。
        sample[target] = weight.shift().where(adjacent, weight)
    sample = sample.loc[sample['Filling'].eq(0) & sample['date'].isin(risk_free_rates.index)]# 筛选参与市场收益率计算的样本：排除停牌、仅保留需要计算因子的交易日期（只是借用无风险收益率序列的日期索引来筛选行情）
    result = risk_free_rates.to_frame()
    for i, weight in ((1, 'lag_float'), (2, 'lag_total')): # 计算市场风险溢价
        name = f'Market{i}'
        value = weighted_mean_by_group(sample, ['date'], 'offer_return', weight, name).set_index('date')[name]# 计算每日市场加权收益率
        result[name] = value
        result[f'RiskPremium{i}'] = result[name] - result['rf']# 计算市场风险溢价
    return result


def portfolio_returns(daily_quotes, formation_labels):
    """按固定六月权重计算组合日收益，再合成各口径的因子。"""
    valid_quotes = daily_quotes['Filling'].eq(0) & daily_quotes['Dretwd'].notna() # 筛选有效日行情：排除填充和考虑现金红利再投资的日收益率的情况
    labeled_quotes = daily_quotes.loc[valid_quotes].merge(# 将日行情与组合标签匹配
        formation_labels, on='Stkcd', how='inner', validate='many_to_one',
    )
    exclude_profitability = ( # 处理金融行业股票
        labeled_quotes['date'].lt(PROFIT_CHANGE) & labeled_quotes['financial']
    )
    labeled_quotes.loc[exclude_profitability, ['op_group', 'op_group_2']] = np.nan
    model_parts = {key: [] for key in RESULT_KEYS}
    # 联合组合只有在规模和三项特征的标签都有效时才可入组。
    joint_input_columns = ['date', *JOINT_GROUP_COLUMNS, 'offer_return', *WEIGHTS.values()]
    joint_quotes = labeled_quotes[joint_input_columns].dropna(subset=list(JOINT_GROUP_COLUMNS))
    for weight_method, weight_column in WEIGHTS.items():
        spread_parts = []
        for feature_name in ('bm3', 'bm5', 'op', 'inv'):
            group_column = f'{feature_name}_group'# 筛选当前特征的有效样本
            feature_quotes = labeled_quotes.loc[labeled_quotes[group_column].notna()]
            group_returns = weighted_mean_by_group(
                feature_quotes, ['date', 'size_group', group_column],
                'offer_return', weight_column, 'portfolio_return',
            )# 计算六组每日收益率
            spread_parts.append(make_ff_2x3_factors(group_returns, feature_name))
        feature_spreads = pd.concat(spread_parts, axis=1) # 横向拼接四张表
        three_factors = pd.DataFrame({'SMB': feature_spreads['size_bm3'], 'HML': feature_spreads['bm3']}) # 正式构建三因子与五因子
        five_factors = pd.DataFrame({
            'SMB': feature_spreads[['size_bm5', 'size_op', 'size_inv']].mean(axis=1, skipna=False),
            'HML': feature_spreads['bm5'], 'RMW': feature_spreads['op'], 'CMA': -feature_spreads['inv'],
        })
        model_parts[(3, 0)].append(three_factors.add_suffix(str(weight_method)))
        model_parts[(5, 1)].append(five_factors.add_suffix(str(weight_method)))

        # 规模与每项特征分别交叉，每项使用自身有值的股票。
        two_by_two_spreads = []
        for feature_name in ('bm5', 'op', 'inv'):
            group_column = f'{feature_name}_group_2'
            feature_quotes = labeled_quotes.loc[labeled_quotes[group_column].notna()]
            group_returns = weighted_mean_by_group(
                feature_quotes, ['date', 'size_group', group_column],
                'offer_return', weight_column, 'portfolio_return',
            )
            two_by_two_spreads.append(make_ff_2x2_factors(group_returns, feature_name))
        spreads = pd.concat(two_by_two_spreads, axis=1)
        two_by_two_factors = pd.DataFrame({
            'SMB': spreads[['size_bm5', 'size_op', 'size_inv']].mean(axis=1, skipna=False),
            'HML': spreads['bm5'], 'RMW': spreads['op'], 'CMA': -spreads['inv'],
        })
        model_parts[(5, 2)].append(two_by_two_factors.add_suffix(str(weight_method)))

        joint_returns = weighted_mean_by_group(
            joint_quotes, ['date', *JOINT_GROUP_COLUMNS],
            'offer_return', weight_column, 'portfolio_return',
        )
        joint_factors = make_ff_16_factors(joint_returns)
        model_parts[(5, 3)].append(joint_factors.add_suffix(str(weight_method)))

    return {key: pd.concat(parts, axis=1) for key, parts in model_parts.items()}


def calculate_factors(input_dir, rate_file, start, end):
    """一次读入原始行情，逐年计算日度三因子和五因子。"""
    input_dir = Path(input_dir)
    calendar = pd.read_csv(input_path(input_dir, 'CER_Cale.csv'), parse_dates=['Clddt'])
    # 读取日历文件
    trading_dates = calendar.loc[calendar['Markettype'].eq(1) & calendar['Statse'].eq('O'), 'Clddt']
    # 只保留上证交易所开市日，去重并按时间排序。
    trading_dates = trading_dates.drop_duplicates().sort_values()
    # 以交易日序号之差识别相邻交易日。
    trading_day_numbers = pd.Series(
        np.arange(len(trading_dates)), index=pd.DatetimeIndex(trading_dates)
    )
    # 取每月月末交易日，供六月和十二月分组使用。
    month_ends = trading_dates.groupby([trading_dates.dt.year, trading_dates.dt.month]).max()
    requested_trading_dates = trading_dates.loc[trading_dates.between(start, end)]
    if requested_trading_dates.empty:
        raise ValueError('所选区间没有交易日')
    rate = pd.read_csv(rate_file, parse_dates=['ChangeDate']).sort_values('ChangeDate')# 读取利率文件
    rate = rate.loc[rate['ChangeDate'].le('2015-10-24'), ['ChangeDate', 'LumpFixed3Month']]# 保留截止2015年10月24日的三个月定存基准利率
    rate = pd.merge_asof(
        requested_trading_dates.to_frame('date'), rate, left_on='date', right_on='ChangeDate'
    ).set_index('date')# 将利率文件转换为日度数据
    risk_free_rates = np.expm1(np.log1p(rate['LumpFixed3Month'] / 100) / 365).rename('rf')
    if risk_free_rates.isna().any():
        raise ValueError('部分交易日缺少三个月定存基准利率')

    financials = load_financials(input_dir)
    shares = load_share_structure(input_dir)
    industry = load_industry(input_dir)
    public_offerings = load_public_offerings(input_dir)
    companies = pd.read_csv( # 读取公司文件
        input_path(input_dir, 'TRD_Co.csv'), usecols=['Stkcd', 'Listdt', 'Ipoprc'],
        dtype={'Stkcd': 'int32'}, parse_dates=['Listdt'],
    ).drop_duplicates('Stkcd').set_index('Stkcd')

    yearly_factors = {key: [] for key in RESULT_KEYS}  # 各口径的年度日收益。
    prior_labels = None # 用于存储上一年度六月形成的投资组合分组标签
    last_december_trades = previous_december = None # 截至上一年十二月末的最近实际交易记录和上一年十二月末的股票行情数据
    covered_trade_dates = pd.DatetimeIndex([])# 创建一个空的日期索引，用于记录后续已经覆盖的交易日，最终检查因子计算是否遗漏交易日
    for quote_year, daily_quotes in read_daily_years(
        input_dir, end.year, trading_day_numbers.index, shares, companies, public_offerings
    ):
        december_end = month_ends.get((quote_year, 12), pd.NaT) # 获取当年12月最后一个交易日
        december_quotes = daily_quotes.loc[daily_quotes['date'].eq(december_end)]
        year_risk_free = risk_free_rates.loc[risk_free_rates.index.year == quote_year]# 获取当年的无风险收益率
        # 起始年前一年的六月分组供首年上半年使用。已经获取上一年末的股票行情
        if quote_year >= start.year - 1 and previous_december is not None:
            june_end = month_ends.get((quote_year, 6), pd.NaT)# 获取当年6月最后一个交易日
            need_formation = quote_year < end.year or end.month >= 7
            current_labels = None
            if need_formation:# 它是一个布尔变量，用于判断：当前年份是否需要在6月末重新进行股票分组。
                june_quotes = daily_quotes.loc[daily_quotes['date'].eq(june_end)]
                if june_quotes.empty:
                    raise ValueError(f'{quote_year} 年组合缺少六月末行情')
                annual_reports = financials.loc[financials['year'].eq(quote_year - 1)]# 提取上一年度的财务数据
                current_labels = form_portfolios( # 调用投资组合形成函数
                    june_quotes, previous_december, annual_reports, shares, industry,
                    trading_day_numbers, june_end, month_ends.at[(quote_year - 1, 12)],
                    last_december_trades,
                )

            # 当年上半年沿用上一轮标签，下半年使用当年六月标签。
            if not year_risk_free.empty:
                print(f'计算 {quote_year} 年日度因子', flush=True)
                selected_quotes = daily_quotes.loc[daily_quotes['date'].isin(year_risk_free.index)].copy() # 提取需要计算因子的日行情
                has_trade = selected_quotes['Filling'].eq(0) & selected_quotes['Dretwd'].notna() # 只有当filling为0且Dretwd不为空时，才认为该股票在该交易日有实际交易，才会参与到因子收益率的计算中。
                covered_trade_dates = covered_trade_dates.union(
                    pd.DatetimeIndex(selected_quotes.loc[has_trade, 'date'].unique())
                )
                selected_quotes['financial'] = mark_financials(
                    selected_quotes.loc[
                        selected_quotes['date'].lt(PROFIT_CHANGE) & selected_quotes['Filling'].eq(0)
                    ],
                    industry,
                ).reindex(selected_quotes.index).eq(True)
                year_market = market_returns( # 市场风险溢价因子
                    daily_quotes, previous_december, trading_day_numbers, year_risk_free
                )
                year_portfolios = {key: [] for key in RESULT_KEYS}
                for second_half, formation_labels in ((False, prior_labels), (True, current_labels)):# 分别计算上半年和下半年的组合收益率
                    part = selected_quotes.loc[selected_quotes['date'].dt.month.ge(7).eq(second_half)]# 提取对应半年的日行情
                    if not part.empty:
                        if formation_labels is None:
                            raise ValueError(f'{quote_year} 年的日度收益缺少对应六月分组')
                        for key, factor in portfolio_returns(part, formation_labels).items():
                            year_portfolios[key].append(factor)
                for key, half_tables in year_portfolios.items():
                    year_feature_factors = pd.concat(half_tables)
                    year_factor_table = year_market.join(# 合并市场因子
                        year_feature_factors, validate='one_to_one'
                    ).rename_axis('date').reset_index()
                    yearly_factors[key].append(year_factor_table)
            prior_labels = current_labels

        # 无请求交易日的历史年份也更新十二月行情和最近实际成交。
        if not december_quotes.empty:
            previous_december = december_quotes
            last_december_trades = last_actual_trades(last_december_trades, daily_quotes, december_end)# 结合之前保存的实际交易记录和1999年全年的行情，找到截至1999年末，每只股票最近一次实际交易的日期及其流通市值。

    missing = pd.DatetimeIndex(requested_trading_dates).difference(covered_trade_dates)
    if not missing.empty:# 检查是否遗漏交易日
        raise ValueError(f'原始行情缺少 {len(missing)} 个交易日，首个为 {missing[0].date()}')
    results = {}  # 按模型和组合类型保留正式因子列，交易日升序。
    for (model, method), parts in yearly_factors.items():
        formal_columns = ['date', 'rf', *factor_return_columns(model)]
        combined_factors = pd.concat(parts, ignore_index=True)
        results[(model, method)] = combined_factors.loc[:, formal_columns].sort_values(
            'date', ignore_index=True
        )
    return results


def load_official(input_dir):
    """读入同一市场的发布值，逐个组合类型保留各自交易日序列。"""
    result = {}
    for model, file in ((3, 'STK_MKT_THRFACDAY.csv'), (5, 'STK_MKT_FIVEFACDAY.csv')):
        data = pd.read_csv(input_path(Path(input_dir), file), parse_dates=['TradingDate'])
        market = data.loc[data['MarkettypeID'].eq('P9714')]
        cols = ['TradingDate', *factor_return_columns(model)]
        if model == 3:
            result[(3, 0)] = market[cols].rename(columns={'TradingDate': 'date'})
            continue
        for method in FIVE_FACTOR_METHODS:
            result[(5, method)] = market.loc[
                market['Portfolios'].eq(method), cols
            ].rename(columns={'TradingDate': 'date'})
    return result


def comparison_metrics(results, official, start, end):
    """分别核对各方法的同日收益、误差和缺失情况。"""
    rows = []
    for (model, method), table in results.items():
        current = table.loc[table['date'].between(start, end)]
        ref = official[(model, method)]
        ref = ref.loc[ref['date'].between(start, end)]
        if current.empty and ref.empty:
            continue
        joined = current.merge(
            ref, on='date', how='outer', suffixes=('_calc', '_official'), validate='one_to_one'
        )
        for factor in FACTORS[model]:# 计算误差
            for i in WEIGHTS:
                col = f'{factor}{i}'
                actual, target = joined[f'{col}_calc'], joined[f'{col}_official']
                error = (actual - target) * 10_000
                rows.append({
                    '模型': '三因子' if model == 3 else '五因子',
                    '组合方式': FIVE_FACTOR_METHODS[method] if model == 5 else '2×3',
                    '因子': FACTOR_NAMES[factor], '加权': '流通市值' if i == 1 else '总市值',
                    '配对交易日': int(error.count()),
                    '官方有效日数': int(target.notna().sum()),
                    '官方有值自算缺失日数': int((target.notna() & actual.isna()).sum()),
                    '自算有值官方缺失日数': int((actual.notna() & target.isna()).sum()),
                    '相关系数': actual.corr(target),
                    '均方根误差（基点）': np.sqrt(error.pow(2).mean()),
                    '平均绝对误差（基点）': error.abs().mean(), '平均偏差（基点）': error.mean(),
                })
    return pd.DataFrame(rows)


def build_argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--input-dir', type=Path, default=INPUT_DIR, help='国泰安原始数据目录')
    parser.add_argument('--rate-file', type=Path, default=RATE_FILE, help='三个月定存基准利率文件')
    parser.add_argument('--start', type=pd.Timestamp, default=START, help='起始日期，默认 2000-01-01')
    parser.add_argument('--end', type=pd.Timestamp, default=END, help='终止日期，默认 2026-08-19')
    parser.add_argument('--compare-only', action='store_true', help='只计算并显示对照统计，不保存结果文件')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR, help='因子结果保存目录')
    return parser


def validate_arguments(parser, args):
    if not START <= args.start <= args.end <= END:
        parser.error('日期须在 2000-01-01 至 2026-08-19 之间，且起始日期不能晚于终止日期')
    if not args.input_dir.is_dir():
        parser.error(f'找不到国泰安原始数据目录 {args.input_dir}')
    if not args.rate_file.is_file():
        parser.error(f'找不到基准利率表 {args.rate_file}，请指定利率文件路径')


def save_daily_factors(results, output_files):
    """每张表一行一个交易日，保存小数形式的因子收益和无风险利率。"""
    next(iter(output_files.values())).parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for key, path in output_files.items():
            table = results[key]
            with path.open('x', encoding='utf-8-sig', newline='') as file:
                created.append(path)
                table.to_csv(file, index=False, date_format='%Y-%m-%d')
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    for path in created:
        print(f'已保存 {path}')


def main():
    parser = build_argument_parser(__doc__)
    args = parser.parse_args()
    validate_arguments(parser, args)
    output_files = {key: args.output_dir / path.name for key, path in OUTPUT_FILES.items()}
    if not args.compare_only:
        for path in output_files.values():
            if path.exists():
                parser.error(f'输出文件已存在，请使用不同的保存目录，避免覆盖。{path}')
    results = calculate_factors(args.input_dir, args.rate_file, args.start, args.end)
    official = load_official(args.input_dir)
    for title, period_start, period_end in (
        ('所选完整区间', START, END),
        ('主样本', START, MAIN_END),
        ('2023 年换组前', START, PROFIT_CHANGE - pd.Timedelta(days=1)),
        ('2023 年下半年至 2025 年', PROFIT_CHANGE, MAIN_END),
        ('2026 年上半年', pd.Timestamp('2026-01-01'), pd.Timestamp('2026-06-30')),
        ('2026 年六月换组后', pd.Timestamp('2026-07-01'), END),
    ):
        begin, end = max(args.start, period_start), min(args.end, period_end)# 确定实际检验区间
        if begin > end:# 计算并打印检验结果
            continue
        comparison = comparison_metrics(results, official, begin, end)
        if not comparison.empty:
            print(f'\n{title}  {begin.date()} 至 {end.date()}')
            with pd.option_context('display.unicode.east_asian_width', True):
                print(comparison.to_string(index=False, float_format=lambda value: f'{value:.6f}'))
    if not args.compare_only:
        save_daily_factors(results, output_files)


if __name__ == '__main__':
    main()
