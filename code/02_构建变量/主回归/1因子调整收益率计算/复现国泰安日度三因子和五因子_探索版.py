"""逐单元查看沪深日度三因子和五因子的计算过程。

从上到下运行代码单元。第一格设置计算区间、数据路径和预览对象。
也可在命令行用 --preview-date 和 --preview-stock-code 指定预览对象。
"""

# %% 00. 导入库并设置日期、路径和预览对象
import argparse
import re
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

source_file: str | None = globals().get('__file__')
running_as_script: bool = (
    __name__ == '__main__'
    and source_file is not None
    and Path(sys.argv[0]).resolve() == Path(source_file).resolve()
)
ROOT: Final[Path] = (
    Path(source_file).resolve().parents[4]
    if running_as_script and source_file is not None
    else Path('/Volumes/苹果资料/mmm复现数据包')
)
INPUT_DIR: Final[Path] = ROOT / 'input/CSMAR'
RATE_FILE: Final[Path] = (
    Path.home() / 'Desktop/课程学习/研一/研一下/FF-3/input'
    / '金融机构人民币存贷款基准利率调整表（1952-09-15至2025-05-20）'
    / 'MBK_FINRMBDEPOSITLOAND.csv'
)
START: Final[pd.Timestamp] = pd.Timestamp('2000-01-01')
END: Final[pd.Timestamp] = pd.Timestamp('2026-08-19')
MAIN_END: Final[pd.Timestamp] = pd.Timestamp('2025-12-31')
PREVIEW_ROWS: Final[int] = 5

sample_start: pd.Timestamp = START
sample_end: pd.Timestamp = END
input_dir: Path = INPUT_DIR
rate_file: Path = RATE_FILE
# 预览日期留空时使用所选区间的最后一个交易日。
preview_date: str | pd.Timestamp | None = None  # 例如 '2025-07-01'
preview_stock_code: str | int | None = None  # 例如 '000001'

SME_MERGER: Final[pd.Timestamp] = pd.Timestamp('2021-04-06')
PROFIT_CHANGE: Final[pd.Timestamp] = pd.Timestamp('2023-07-01')
MARKETS: Final[tuple[int, ...]] = (1, 4, 16, 32)  # 沪深主板、创业板和科创板
MAIN_BOARD: Final[tuple[int, ...]] = (1, 4)
CAP_COLUMNS: Final[tuple[str, ...]] = (
    'Dsmvosd', 'Dsmvtll', 'Dsmvtl2', 'Dsmvtl3',
) # 流通市值 + 3个口径总市值 指标
WEIGHTS: Final[dict[int, str]] = {1: 'float_cap', 2: 'total_cap'}# 选择使用流通市值或者总市值加权
FACTOR_NAMES: Final[dict[str, str]] = {
    'RiskPremium': '市场风险溢价',
    'SMB': '规模',
    'HML': '价值',
    'RMW': '盈利能力',
    'CMA': '投资',
}
FACTORS: Final[dict[int, tuple[str, ...]]] = {
    3: ('RiskPremium', 'SMB', 'HML'),
    5: tuple(FACTOR_NAMES),
}
# 键为（因子模型，国泰安组合类型）。三因子用 0 表示固定分组。
FIVE_FACTOR_METHODS: Final = {1: '2×3', 2: '2×2', 3: '2×2×2×2'}
RESULT_KEYS: Final = ((3, 0), (5, 1), (5, 2), (5, 3))
RESULT_NAMES: Final = {
    (3, 0): '三因子',
    **{(5, method): f'五因子（{label}）' for method, label in FIVE_FACTOR_METHODS.items()},
}
# 五因子两种二分法共同使用的三项特征，以及 16 组的四维标签列。
FIVE_FACTOR_FEATURES: Final = ('bm5', 'op', 'inv')
JOINT_GROUP_COLUMNS: Final = ('size_group', 'bm5_group_2', 'op_group_2', 'inv_group_2')
INDUSTRY_DATES: Final[tuple[tuple[str, pd.Timestamp, pd.Timestamp], ...]] = (
    ('P0201', pd.Timestamp.min, pd.Timestamp('2012-10-26')),
    ('P0207', pd.Timestamp('2012-10-26'), pd.Timestamp('2023-05-01')),
    ('P0221', pd.Timestamp('2023-05-01'), pd.Timestamp.max),
)
PERIODS: Final[tuple[tuple[str, pd.Timestamp, pd.Timestamp], ...]] = (
    ('所选完整区间', START, END),
    ('主样本', START, MAIN_END),
    ('2023 年换组前', START, PROFIT_CHANGE - pd.Timedelta(days=1)),
    ('2023 年下半年至 2025 年', PROFIT_CHANGE, MAIN_END),
    ('2026 年上半年', pd.Timestamp('2026-01-01'), pd.Timestamp('2026-06-30')),
    ('2026 年六月换组后', pd.Timestamp('2026-07-01'), END),
)

parser: argparse.ArgumentParser | None = None
if running_as_script:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--input-dir', type=Path, default=input_dir, help='国泰安原始数据目录'
    )
    parser.add_argument(
        '--rate-file', type=Path, default=rate_file, help='三个月定存基准利率文件'
    )
    parser.add_argument(
        '--start', type=pd.Timestamp, default=sample_start, help='计算起始日期'
    )
    parser.add_argument(
        '--end', type=pd.Timestamp, default=sample_end, help='计算终止日期'
    )
    parser.add_argument(
        '--preview-date', type=pd.Timestamp, default=preview_date,
        help='预览交易日，默认取计算区间内最后一个交易日',
    )
    parser.add_argument(
        '--preview-stock-code', default=preview_stock_code,
        help='预览股票代码，例如 000001',
    )
    arguments: argparse.Namespace = parser.parse_args()
    input_dir = arguments.input_dir
    rate_file = arguments.rate_file
    sample_start = arguments.start
    sample_end = arguments.end
    preview_date = arguments.preview_date
    preview_stock_code = arguments.preview_stock_code

configuration_error: str | None = None
if not START <= sample_start <= sample_end <= END:
    configuration_error = '日期须在 2000-01-01 至 2026-08-19 之间，且起始日期不能晚于终止日期'
elif not input_dir.is_dir():
    configuration_error = f'找不到国泰安原始数据目录 {input_dir}'
elif not rate_file.is_file():
    configuration_error = f'找不到基准利率表 {rate_file}，请指定利率文件路径'
if configuration_error is not None:
    if parser is not None:
        parser.error(configuration_error)
    raise ValueError(configuration_error)

trace_stock_code: int | None = None
if preview_stock_code is not None:
    stock_code_text: str = str(preview_stock_code).strip()
    if re.fullmatch(r'[0-9]{1,6}', stock_code_text) is None:
        stock_code_error: str = '预览股票代码须为一至六位数字，例如 000001'
        if parser is not None:
            parser.error(stock_code_error)
        raise ValueError(stock_code_error)
    trace_stock_code = int(stock_code_text)


def input_path(folder: Path, filename: str) -> Path:
    """在原始数据目录的直接子目录中定位唯一一份指定文件。"""
    matching_paths: list[Path] = sorted(folder.glob(f'*/{filename}'))
    if len(matching_paths) != 1:
        raise ValueError(
            f'{folder} 应有一份 {filename}，找到 {len(matching_paths)} 份'
        )
    return matching_paths[0]


def factor_return_columns(model: int) -> list[str]:
    """按正式输出顺序返回指定模型的因子收益列名。"""
    columns: list[str] = []
    factor_name: str
    weight_method: int
    for factor_name in FACTORS[model]:
        for weight_method in WEIGHTS:
            columns.append(f'{factor_name}{weight_method}')
    return columns


def stock_rows(
    table: pd.DataFrame,
    stock_code: int | None,
    *,
    column: str = 'Stkcd',
) -> pd.DataFrame:
    """按指定股票选取记录，兼容六位字符串和数值代码。"""
    if stock_code is None:
        return table
    if column in table.columns:
        codes: pd.Series | pd.Index = table[column]
    elif table.index.name == column:
        codes = table.index
    else:
        raise KeyError(f'预览表缺少股票代码列或同名索引 {column}')
    if pd.api.types.is_numeric_dtype(codes.dtype):
        return table.loc[codes == stock_code]
    stock_code_candidates: tuple[int | str, ...] = (
        stock_code, str(stock_code), f'{stock_code:06d}',
    )
    return table.loc[codes.isin(stock_code_candidates)]


# 每项预览是一段说明和一张可选的小表。
PreviewEntry = tuple[str, pd.DataFrame | None]


def show_preview_entries(entries: Sequence[PreviewEntry]) -> None:
    """显示已截取的样例，供查看单元重复运行。"""
    with pd.option_context('display.unicode.east_asian_width', True):
        for message, rows in entries:
            print(message)
            if rows is not None:
                print(rows.to_string(index=rows.index.name is not None, na_rep='—'))


def show_stage(
    title: str,
    *,
    before: pd.DataFrame,
    after: pd.DataFrame,
    keys: str,
    reasons: str,
    before_rows: pd.DataFrame | None = None,
    after_rows: pd.DataFrame | None = None,
    preview_entries: list[PreviewEntry] | None = None,
    stock_code: int | None = None,
) -> None:
    """记录完整阶段的行列数，只保留最多五行样例供展示。"""
    entries: list[PreviewEntry] = [(
        f'\n【{title}】\n合并键或筛选键：{keys}\n处理口径：{reasons}', None,
    )]
    for side, table, preferred_rows in (
        ('处理前', before, before_rows),
        ('处理后', after, after_rows),
    ):
        sample_rows = (table if preferred_rows is None else preferred_rows).head(PREVIEW_ROWS)
        caption = f'{side}：{table.shape[0]:,} 行 × {table.shape[1]:,} 列'
        # 组合汇总后的行以交易日或组合为键，股票提示只用于个股表。
        show_stock = stock_code is not None and (
            'Stkcd' in table.columns or table.index.name == 'Stkcd'
        )
        if show_stock:
            caption += f'\n股票 {stock_code:06d} 的样例'
        if sample_rows.empty:
            caption += '\n此侧无符合预览条件的记录。'
        entries.append((caption, sample_rows.copy() if not sample_rows.empty else None))

        if preferred_rows is not None and len(sample_rows) < 3:
            additional_rows = table.head(PREVIEW_ROWS * 2)
            if show_stock:
                stock_index = stock_rows(additional_rows, stock_code).index
                additional_rows = additional_rows.loc[~additional_rows.index.isin(stock_index)]
            if table.index.name in sample_rows.columns and table.index.name not in table.columns:
                additional_rows = additional_rows.reset_index()
            shared_columns = sample_rows.columns.intersection(additional_rows.columns)
            if len(shared_columns):
                additional_rows = additional_rows.loc[:, shared_columns]
                if not show_stock and not sample_rows.empty:
                    samples = pd.concat([
                        sample_rows.loc[:, shared_columns], additional_rows,
                    ], ignore_index=True)
                    duplicates = samples.duplicated().iloc[len(sample_rows):].to_numpy()
                    additional_rows = additional_rows.loc[~duplicates]
            additional_rows = additional_rows.head(PREVIEW_ROWS - len(sample_rows))
            if not additional_rows.empty:
                entries.append(('补充样例（原表其他记录）', additional_rows.copy()))

    if preview_entries is None:
        show_preview_entries(entries)
    else:
        preview_entries.extend(entries)


# %% 01. 整理交易日历并计算日度无风险利率
calendar_path: Path = input_path(input_dir, 'CER_Cale.csv')
calendar_source: pd.DataFrame = pd.read_csv(
    calendar_path, parse_dates=['Clddt']
)
calendar_market: pd.Series = calendar_source['Markettype'].eq(1)
calendar_open: pd.Series = calendar_source['Statse'].eq('O')
trading_dates: pd.Series = calendar_source.loc[
    calendar_market & calendar_open, 'Clddt'
].drop_duplicates().sort_values()
trading_day_numbers: pd.Series = pd.Series(  # 相邻开市日的序号相差 1。
    np.arange(len(trading_dates)), index=pd.DatetimeIndex(trading_dates)
)
month_ends: pd.Series = trading_dates.groupby(
    [trading_dates.dt.year, trading_dates.dt.month]
).max()
requested_trading_dates: pd.Series = trading_dates.loc[
    trading_dates.between(sample_start, sample_end)
]
if requested_trading_dates.empty:
    raise ValueError('所选区间没有交易日')
trace_date: pd.Timestamp = pd.Timestamp(
    requested_trading_dates.iloc[-1] if preview_date is None else preview_date
)
if trace_date not in pd.DatetimeIndex(requested_trading_dates):
    preview_date_error: str = '预览日期须为所选计算区间内的交易日'
    if parser is not None:
        parser.error(preview_date_error)
    raise ValueError(preview_date_error)

preview_trading_dates: pd.Series = requested_trading_dates.loc[
    requested_trading_dates.le(trace_date)
].tail(PREVIEW_ROWS)
calendar_window: pd.Series = calendar_source['Clddt'].between(
    trace_date - pd.Timedelta(days=PREVIEW_ROWS - 1), trace_date
)
calendar_window_rows: pd.DataFrame = calendar_source.loc[
    calendar_window & calendar_market
].sort_values('Clddt').tail(PREVIEW_ROWS - 1)
calendar_other_market: pd.DataFrame = calendar_source.loc[
    ~calendar_market & calendar_source['Clddt'].eq(trace_date)
].head(1)
requested_table: pd.DataFrame = requested_trading_dates.to_frame('date')
print(f'预览交易日：{trace_date.date()}')
if trace_stock_code is not None:
    print(f'追踪股票：{trace_stock_code:06d}')
show_stage(
    f'交易日历 {calendar_path.name}',
    before=calendar_source,
    after=requested_table,
    keys='日历日期 Clddt、市场类型 Markettype。输出键为交易日 date。',
    reasons='选市场代码 1 的开市行，按日期去重和排序，再保留计算区间内的交易日。',
    before_rows=pd.concat([calendar_window_rows, calendar_other_market]),
    after_rows=preview_trading_dates.to_frame('date'),
)
del (
    calendar_source, calendar_market, calendar_open, calendar_window,
    calendar_window_rows, calendar_other_market,
)

rate_source: pd.DataFrame = pd.read_csv(
    rate_file, parse_dates=['ChangeDate']
).sort_values('ChangeDate')
eligible_rates: pd.DataFrame = rate_source.loc[
    rate_source['ChangeDate'].le('2015-10-24'),
    ['ChangeDate', 'LumpFixed3Month'],
]
matched_rates: pd.DataFrame = pd.merge_asof(
    requested_table, eligible_rates, left_on='date', right_on='ChangeDate'
).set_index('date')

# 将年利率折算为日利率
risk_free_rates: pd.Series = np.expm1(  # 年利率转小数，按 365 天复利折算。
    np.log1p(matched_rates['LumpFixed3Month'] / 100) / 365
).rename('rf')
if risk_free_rates.isna().any():
    raise ValueError('部分交易日缺少三个月定存基准利率')
daily_rates: pd.DataFrame = matched_rates.assign(rf=risk_free_rates)
latest_rate_date: pd.Timestamp = matched_rates.at[trace_date, 'ChangeDate']
show_stage(
    f'三个月定存利率 {rate_file.name}',
    before=rate_source,
    after=daily_rates,
    keys='交易日 date 向前匹配最近的利率生效日 ChangeDate（含当日）。',
    reasons='沿用 2015-10-24 利率截点，按全年 365 天复利折算。后续使用日利率 rf。',
    before_rows=rate_source.loc[
        rate_source['ChangeDate'].le(latest_rate_date)
    ].tail(PREVIEW_ROWS),
    after_rows=daily_rates.loc[daily_rates.index.isin(preview_trading_dates)],
)
del rate_source, eligible_rates, matched_rates, daily_rates


# %% 02. 读取国泰安发布的因子对照表
official: dict[tuple[int, int], pd.DataFrame] = {}
official_model: int
official_filename: str
for official_model, official_filename in (
    (3, 'STK_MKT_THRFACDAY.csv'),
    (5, 'STK_MKT_FIVEFACDAY.csv'),
):
    official_source: pd.DataFrame = pd.read_csv(
        input_path(input_dir, official_filename), parse_dates=['TradingDate']
    )
    official_market: pd.DataFrame = official_source.loc[
        official_source['MarkettypeID'].eq('P9714')
    ]
    official_columns: list[str] = factor_return_columns(official_model)
    official_methods = FIVE_FACTOR_METHODS if official_model == 5 else (0,)
    for method in official_methods:
        result_key = (official_model, method)
        method_rows = (
            official_market.loc[official_market['Portfolios'].eq(method)]
            if official_model == 5 else official_market
        )
        official_table = method_rows[['TradingDate', *official_columns]].rename(
            columns={'TradingDate': 'date'}
        )
        if official_table['date'].duplicated().any():
            raise ValueError(f'国泰安{RESULT_NAMES[result_key]}同一交易日出现多条记录')
        official[result_key] = official_table
        show_stage(
            f'国泰安{RESULT_NAMES[result_key]}对照表 {official_filename}',
            before=official_source,
            after=official_table,
            keys='交易日 TradingDate、市场 MarkettypeID。五因子另取组合方式 Portfolios。',
            reasons=(
                f'保留沪深指定市场 P9714 的日度因子，五因子组合类型取 {method}。'
                if official_model == 5 else '保留沪深指定市场 P9714 的日度三因子。'
            ),
            before_rows=method_rows.loc[
                method_rows['TradingDate'].isin(preview_trading_dates)
            ].sort_values('TradingDate', ascending=False, kind='stable'),
            after_rows=official_table.loc[official_table['date'].isin(preview_trading_dates)],
        )
del official_source, official_market, method_rows, official_table


# %% 03. 合并年报并计算账面权益、营业利润和投资增长
balance_items: dict[str, str] = {
    'A003000000': 'equity',
    'A002208000': 'tax_liability',
    'A001222000': 'tax_asset',
    'A003112101': 'preferred_stock',
    'A001000000': 'assets',
}
income_items: dict[str, str] = {
    'B001101000': 'revenue',
    'B001201000': 'cost',
    'B001209000': 'selling_expense',
    'B001210000': 'admin_expense',
}

financial_keys: list[str] = ['Stkcd', 'year']
annual_tables: list[pd.DataFrame] = []
trace_fiscal_year: int = trace_date.year - (2 if trace_date.month < 7 else 1)
preview_first_fiscal_year: int = trace_fiscal_year - PREVIEW_ROWS + 1
fiscal_window_start: str = f'{preview_first_fiscal_year}-01-01'
fiscal_year_end: str = f'{trace_fiscal_year}-12-31'
report_filename: str
report_columns: dict[str, str]
report_type_column: str
report_type_value: str | int
for report_filename, report_columns, report_type_column, report_type_value in (
    ('FS_Combas.csv', balance_items, 'Typrep', 'A'),
    ('FS_Comins.csv', income_items, 'Typrep', 'A'),
    ('IAR_Rept.csv', {'Annodt': 'announced'}, 'Reptyp', 4),
):
    report_source: pd.DataFrame = pd.read_csv(
        input_path(input_dir, report_filename),
        usecols=['Stkcd', 'Accper', report_type_column, *report_columns],
        dtype={'Stkcd': 'int32', 'Accper': str},
    )
    annual_selection: pd.Series = (
        report_source['Accper'].str.fullmatch(r'\d{4}-12-31', na=False)
        & report_source[report_type_column].eq(report_type_value)
    )
    annual_report: pd.DataFrame = report_source.loc[annual_selection].copy()
    annual_report['year'] = annual_report['Accper'].str[:4].astype(int)
    annual_report = annual_report.rename(columns=report_columns)[
        [*financial_keys, *report_columns.values()]
    ]
    annual_tables.append(annual_report)
    report_before_rows: pd.DataFrame = stock_rows(
        report_source, trace_stock_code
    )
    report_after_rows: pd.DataFrame = stock_rows(
        annual_report, trace_stock_code
    )
    report_before_rows = report_before_rows.loc[
        report_before_rows['Accper'].between(
            fiscal_window_start, fiscal_year_end
        )
    ].sort_values('Accper', ascending=False, kind='stable').head(PREVIEW_ROWS)
    report_before_rows = report_before_rows.assign(
        保留=annual_selection.loc[report_before_rows.index]
    )
    show_stage(
        f'财务源表 {report_filename}',
        before=report_source,
        after=annual_report,
        keys=(
            f'股票代码 Stkcd、报表期 Accper、报表类型 {report_type_column}。'
            '年报合并键为 Stkcd、year。'
        ),
        reasons=(
            f'保留 12 月 31 日年报，且 {report_type_column} 为 '
            f'{report_type_value} 的记录。'
        ),
        before_rows=report_before_rows,
        after_rows=report_after_rows.loc[
            report_after_rows['year'].between(
                preview_first_fiscal_year, trace_fiscal_year
            )
        ].sort_values('year', ascending=False, kind='stable'),
    )
del report_source, report_before_rows, annual_selection, report_after_rows

annual_balance: pd.DataFrame
annual_income: pd.DataFrame
annual_announcements: pd.DataFrame
annual_balance, annual_income, annual_announcements = annual_tables
# 圣方科技年报确认 2009、2010 年无营业收支，补回导出表中的空值。
# https://static.cninfo.com.cn/finalpage/2011-01-08/58879029.PDF#page=28
no_operations: pd.Series = annual_income['Stkcd'].eq(620) & annual_income['year'].isin((2009, 2010))
annual_income.loc[no_operations, ['revenue', 'cost']] = (
    annual_income.loc[no_operations, ['revenue', 'cost']].fillna(0)
)
annual_income['has_income_statement'] = True
annual_announcements['announced'] = pd.to_datetime(
    annual_announcements['announced'], format='%Y-%m-%d', errors='coerce'
)
previous_assets: pd.DataFrame = annual_balance[
    [*financial_keys, 'assets']
].rename(columns={'assets': 'previous_assets'}).copy()
previous_assets['year'] += 1  # 年份加一，使上年资产按本财年键匹配。
merged_financials: pd.DataFrame = annual_balance.merge(
    previous_assets, on=financial_keys, how='left', validate='one_to_one'
).merge(
    annual_income, on=financial_keys, how='left', validate='one_to_one'
).merge(
    annual_announcements, on=financial_keys, how='left', validate='one_to_one'
)
financial_input_column_count: int = merged_financials.shape[1]
balance_preview: pd.DataFrame = stock_rows(annual_balance, trace_stock_code)
merged_preview: pd.DataFrame = stock_rows(merged_financials, trace_stock_code)
show_stage(
    '年度财务项合并',
    before=annual_balance,
    after=merged_financials,
    keys='股票代码 Stkcd、财年 year，一对一左连接。',
    reasons='以前移匹配的上一财年资产、当年利润表和公告日补充资产负债表。',
    before_rows=balance_preview.loc[
        balance_preview['year'].between(
            preview_first_fiscal_year, trace_fiscal_year
        )
    ].sort_values('year', ascending=False, kind='stable'),
    after_rows=merged_preview.loc[
        merged_preview['year'].between(
            preview_first_fiscal_year, trace_fiscal_year
        )
    ].sort_values('year', ascending=False, kind='stable'),
)
# 账面权益中的递延税和优先股科目缺失按零处理。
merged_financials['book'] = (
    merged_financials['equity'] + merged_financials['tax_liability'].fillna(0)
    - merged_financials['tax_asset'].fillna(0)
    - merged_financials['preferred_stock'].fillna(0)
)
# 复现口径中营收和成本必须有值，两项费用缺失按零处理。
merged_financials['operating_profit'] = (
    merged_financials['revenue'] - merged_financials['cost']
    - merged_financials['selling_expense'].fillna(0)
    - merged_financials['admin_expense'].fillna(0)
)
merged_financials['blank_financial_profit'] = (
    merged_financials['has_income_statement'].eq(True)  # 区分缺利润表和科目全空。
    & merged_financials[list(income_items.values())].isna().all(axis=1)
    & merged_financials['book'].gt(0)
)
merged_financials['inv'] = (  # 两年总资产均为正时，计算资产同比增速。
    merged_financials['assets'].where(merged_financials['assets'].gt(0))
    .div(merged_financials['previous_assets'].where(
        merged_financials['previous_assets'].gt(0)
    )) - 1
)
financials: pd.DataFrame = merged_financials[[
    'Stkcd', 'year', 'announced', 'book', 'operating_profit',
    'blank_financial_profit', 'inv',
]]
derived_financial_preview: pd.DataFrame = stock_rows(
    financials, trace_stock_code
)
show_stage(
    '账面权益、营业利润和资产增长构造',
    before=merged_financials.iloc[:, :financial_input_column_count],
    after=financials,
    keys='股票代码 Stkcd、财年 year。逐公司和财年计算。',
    reasons=(
        '按权益及递延税、优先股科目计算账面权益。营收和成本缺失时利润缺失，'
        '费用缺失按零处理。相邻两年资产均为正时计算增长率。'
    ),
    before_rows=merged_preview.loc[
        merged_preview['year'].between(
            preview_first_fiscal_year, trace_fiscal_year
        )
    ].sort_values('year', ascending=False, kind='stable').iloc[
        :, :financial_input_column_count
    ],
    after_rows=derived_financial_preview.loc[
        derived_financial_preview['year'].between(
            preview_first_fiscal_year, trace_fiscal_year
        )
    ].sort_values('year', ascending=False, kind='stable'),
)
del (
    merged_financials, annual_balance, annual_income, annual_announcements,
    annual_tables, annual_report, previous_assets, balance_preview,
    merged_preview, derived_financial_preview,
)


# %% 04. 整理股本变动、上市信息和行业分类

# 读取并整理股本变动记录，在计算市值和账面市值比时，识别公司是否同时有 B 股或 H 股。
share_paths: list[Path] = sorted(
    (input_dir / '专题研究系列-事件研究').glob('*/ER_Structure.csv')
)
if len(share_paths) != 1:
    raise ValueError(f'股本变动事件表应有一份，实际找到 {len(share_paths)} 份')
share_source: pd.DataFrame = pd.read_csv(
    share_paths[0],
    usecols=[
        'Symbol', 'ChangeDate', 'DeclareDate', 'TradableSharesB',
        'TradableSharesH', 'TradeSharesTotal',
    ],
    dtype={'Symbol': 'int32'},
)
shares: pd.DataFrame = share_source.rename(
    columns={'Symbol': 'Stkcd', 'ChangeDate': 'date'}
)
share_date_column: str
for share_date_column in ('date', 'DeclareDate'):
    shares[share_date_column] = pd.to_datetime(
        shares[share_date_column], format='%Y-%m-%d', errors='coerce'
    )
shares['has_b_shares'] = shares['TradableSharesB'].gt(0)
shares['cross_listed'] = (  # 有 B 股或 H 股。
    shares['has_b_shares'] | shares['TradableSharesH'].gt(0)
)
shares = shares.dropna(subset=['date']).sort_values('date', kind='stable')
share_before_rows: pd.DataFrame = stock_rows(
    share_source, trace_stock_code, column='Symbol'
)
share_after_rows: pd.DataFrame = stock_rows(shares, trace_stock_code)
show_stage(
    f'股本变动事件 {share_paths[0].name}',
    before=share_source,
    after=shares,
    keys='证券代码 Symbol 和变动日期 ChangeDate，映射为 Stkcd 和 date。',
    reasons='排除无有效变动日期的记录，并标记是否有 B 股或跨市场上市。',
    before_rows=share_before_rows.loc[
        share_before_rows['ChangeDate'].le(trace_date.date().isoformat())
    ].sort_values('ChangeDate', ascending=False, kind='stable'),
    after_rows=share_after_rows.loc[
        share_after_rows['date'].le(trace_date)
    ].sort_values('date', ascending=False, kind='stable'),
)
del share_source, share_before_rows, share_after_rows

# 读取并整理上市公司行业分类，按各标准标记金融股。
# 主要影响盈利因子的计算。
industry_source: pd.DataFrame = pd.read_csv(
    input_path(input_dir, 'STK_INDUSTRYCLASS.csv'),
    usecols=[
        'Symbol', 'IndustryClassificationID', 'ImplementDate', 'IndustryCode',
    ],
    dtype=str,
)
classified_industry: pd.DataFrame = industry_source.rename(columns={
    'Symbol': 'Stkcd',
    'IndustryClassificationID': 'standard',
    'ImplementDate': 'date',
})
classified_industry['date'] = pd.to_datetime(
    classified_industry['date'], errors='coerce'
)
classified_industry = classified_industry.dropna(
    subset=['Stkcd', 'date', 'IndustryCode']
).copy()
classified_industry['Stkcd'] = classified_industry['Stkcd'].astype('int32')
financial_industry_prefix: pd.Series = classified_industry['standard'].map(
    {'P0201': 'I', 'P0207': 'J', 'P0221': 'J'}
)
classified_industry['finance'] = classified_industry['IndustryCode'].str[0].eq(
    financial_industry_prefix
)
industry: dict[str, pd.DataFrame] = {}
industry_standard: str
industry_group: pd.DataFrame
for industry_standard, industry_group in classified_industry.groupby(
    'standard'
):
    industry[industry_standard] = industry_group[
        ['date', 'Stkcd', 'finance']
    ].sort_values('date').reset_index(drop=True)
industry_output: pd.DataFrame = (
    pd.concat(industry, names=['standard'])
    .reset_index(level='standard')
    .reset_index(drop=True)
    if industry
    else pd.DataFrame(columns=['standard', 'date', 'Stkcd', 'finance'])
)
industry_before_rows: pd.DataFrame = stock_rows(
    industry_source, trace_stock_code, column='Symbol'
)
industry_after_rows: pd.DataFrame = stock_rows(
    industry_output, trace_stock_code
)
show_stage(
    '上市公司行业分类 STK_INDUSTRYCLASS.csv',
    before=industry_source,
    after=industry_output,
    keys='公司代码、行业分类标准和行业记录生效日期。',
    reasons='排除缺失代码、生效日、行业代码或分类标准的记录，按各标准标记金融股。',
    before_rows=industry_before_rows.loc[
        industry_before_rows['ImplementDate'].le(trace_date.date().isoformat())
    ].sort_values('ImplementDate', ascending=False, kind='stable'),
    after_rows=industry_after_rows.loc[
        industry_after_rows['date'].le(trace_date)
    ].sort_values('date', ascending=False, kind='stable'),
)
del (
    industry_source, classified_industry, industry_output,
    industry_before_rows, industry_after_rows, financial_industry_prefix,
)

# 读取并整理上市公司上市日和发行价，按股票代码去重。
company_source: pd.DataFrame = pd.read_csv(
    input_path(input_dir, 'TRD_Co.csv'),
    usecols=['Stkcd', 'Listdt', 'Ipoprc'],
    dtype={'Stkcd': 'int32'},
    parse_dates=['Listdt'],
)
companies: pd.DataFrame = company_source.drop_duplicates(
    'Stkcd'
).set_index('Stkcd')
show_stage(
    '公司上市资料 TRD_Co.csv',
    before=company_source,
    after=companies,
    keys='股票代码 Stkcd，去重后用作索引。',
    reasons='同一代码保留第一条，保留上市日和发行价供上市首日收益率计算。',
    before_rows=stock_rows(company_source, trace_stock_code),
    after_rows=stock_rows(companies, trace_stock_code),
)
del company_source


# 读取并整理公开增发事件。新股上市日与预案公告日不同，上市首日要用前收盘价计算收益。
offering_paths: list[Path] = sorted(
    (input_dir / '专题研究系列-事件研究').glob('*/ER_PublicOffering.csv')
)
if len(offering_paths) != 1:
    raise ValueError(f'公开增发事件表应有一份，实际找到 {len(offering_paths)} 份')
offering_source: pd.DataFrame = pd.read_csv(
    offering_paths[0],
    usecols=['Symbol', 'DeclareDate', 'ListedDate'],
    parse_dates=['DeclareDate', 'ListedDate'],
).dropna(subset=['Symbol', 'ListedDate'])
offering_source['Stkcd'] = offering_source['Symbol'].astype('int32')
offerings: pd.DataFrame = offering_source.loc[
    offering_source['DeclareDate'].lt(offering_source['ListedDate'])
].drop_duplicates(['Stkcd', 'ListedDate'])[['Stkcd', 'ListedDate']]
show_stage(
    '公开增发事件 ER_PublicOffering.csv',
    before=offering_source,
    after=offerings,
    keys='证券代码 Symbol 和上市日期 ListedDate，映射为 Stkcd 和上市日。',
    reasons=(
        '只保留预案公告日早于上市日的新股上市事件，上市首日按前收盘价重算收益。'
    ),
    before_rows=stock_rows(offering_source, trace_stock_code, column='Symbol'),
    after_rows=offerings.loc[offerings['Stkcd'].eq(trace_stock_code)].head(PREVIEW_ROWS),
)
del offering_source


# %% 05. 行情清理与六月换组
def stock_sample(
    table: pd.DataFrame, stock_code: int | None
) -> pd.DataFrame:
    """只取指定股票的样例，未指定股票时取表头。"""
    return stock_rows(table, stock_code).head(PREVIEW_ROWS)


def nearby_date_rows(table: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """从日度表取指定日及相邻交易日，最多五行。"""
    sorted_table: pd.DataFrame = table.sort_values('date', kind='stable')
    date_position: int = int(sorted_table['date'].searchsorted(date))
    centered_start: int = date_position - PREVIEW_ROWS // 2
    last_start: int = len(sorted_table) - PREVIEW_ROWS
    first_position: int = max(0, min(centered_start, last_start))
    return sorted_table.iloc[first_position:first_position + PREVIEW_ROWS]


def mark_financials(
    observations: pd.DataFrame, industry_by_standard: dict[str, pd.DataFrame]
) -> pd.Series:
    """按日期适用的行业标准识别金融股，未匹配的记录保留。"""
    finance_matches: list[pd.Series] = []
    industry_standard: str
    valid_from: pd.Timestamp
    valid_until: pd.Timestamp
    for industry_standard, valid_from, valid_until in INDUSTRY_DATES:
        period_rows: pd.DataFrame = observations.loc[
            observations['date'].ge(valid_from)
            & observations['date'].lt(valid_until),
            ['Stkcd', 'date'],
        ]
        if not period_rows.empty:
            period_rows = period_rows.rename_axis('row').reset_index()
            period_rows = period_rows.sort_values('date')
            matched_industry: pd.DataFrame = pd.merge_asof(
                period_rows,
                industry_by_standard[industry_standard],
                on='date',
                by='Stkcd',
            )
            finance_flags: pd.Series = matched_industry.set_index('row')[
                'finance'
            ]
            finance_matches.append(finance_flags)
    if not finance_matches:
        return pd.Series(False, index=observations.index)
    financial: pd.Series = pd.concat(finance_matches).reindex(observations.index).eq(True)
    # 中航投资恢复上市时已经营金融业务，原行业表到 2013-04-01 才标为金融。
    # https://static.cninfo.com.cn/finalpage/2012-08-23/61464936.PDF#page=11
    finance_after_restructuring: pd.Series = (
        observations['Stkcd'].eq(600705)
        & observations['date'].ge('2012-08-30')
        & observations['date'].lt('2013-04-01')
    )
    return financial | finance_after_restructuring


def read_daily_years(
    source_directory: Path,
    last_year: int,
    trading_days: pd.DatetimeIndex,
    share_structure: pd.DataFrame,
    listed_companies: pd.DataFrame,
    public_offerings: pd.DataFrame,
    preview_day: pd.Timestamp,
    stock_code: int | None,
    preview_entries: list[PreviewEntry],
) -> Iterator[tuple[int, pd.DataFrame]]:
    """按下载分卷读取年度行情，保留停牌填充供权重和年末回填。"""
    quotes_directory: Path = (
        source_directory / '个股日度收益率（升级测试）1995-01-01至2026'
    )
    quote_columns: list[str] = [
        'Stkcd', 'Trddt', 'Markettype', 'Filling', 'Dretwd', 'Clsprc',
        'PreClosePrice', *CAP_COLUMNS,
    ]
    quote_dtypes: dict[str, str] = {
        'Stkcd': 'int32', 'Markettype': 'int16', 'Filling': 'int8',
    }
    share_flags: pd.DataFrame = share_structure[
        ['Stkcd', 'date', 'has_b_shares', 'cross_listed']
    ]
    preview_year: int = preview_day.year
    preview_source_date: str = preview_day.strftime('%Y-%m-%d')

    download_folder: Path
    for download_folder in sorted(quotes_directory.iterdir()):
        folder_years: list[str] = re.findall(r'\d{4}', download_folder.name)
        if (
            not folder_years
            or int(folder_years[0]) > last_year
            or int(folder_years[-1]) < 1998
        ):
            continue
        preview_in_folder: bool = (
            int(folder_years[0]) <= preview_year <= int(folder_years[-1])
        )
        quote_parts: list[pd.DataFrame] = []
        source_day_parts: list[pd.DataFrame] = []
        quote_file: Path
        for quote_file in sorted(download_folder.glob('TRDNEW_Dalyr*.csv')):
            quote_chunk: pd.DataFrame
            for quote_chunk in pd.read_csv(
                quote_file,
                usecols=quote_columns,
                dtype=quote_dtypes,
                chunksize=400_000,
            ):
                quote_years: pd.Series = (
                    quote_chunk['Trddt'].str[:4].astype('int16')
                )
                keep_quotes: pd.Series = (
                    quote_years.between(1998, last_year)
                    & quote_chunk['Markettype'].isin(MARKETS)
                )
                if preview_in_folder:
                    source_day: pd.DataFrame = quote_chunk.loc[
                        quote_chunk['Trddt'].eq(preview_source_date)
                    ]
                    if not source_day.empty:
                        source_day_parts.append(source_day)
                if keep_quotes.any():
                    quote_parts.append(
                        quote_chunk.loc[keep_quotes].assign(
                            year=quote_years[keep_quotes]
                        )
                    )
        if not quote_parts:
            continue
        folder_quotes: pd.DataFrame = pd.concat(quote_parts, ignore_index=True)
        del quote_parts

        quote_year: int
        year_quotes: pd.DataFrame
        for quote_year, year_quotes in folder_quotes.groupby(
            'year', sort=True
        ):
            is_preview_year: bool = quote_year == preview_year
            if is_preview_year:
                original_quotes: pd.DataFrame = (
                    pd.concat(source_day_parts, ignore_index=True)
                    if source_day_parts
                    else pd.DataFrame(columns=quote_columns)
                )
                eligible_day_quotes: pd.DataFrame = year_quotes.loc[
                    year_quotes['Trddt'].eq(preview_source_date), quote_columns
                ]
                show_stage(
                    f'个股分卷读取和市场筛选（{preview_day.date()} 截面）',
                    before=original_quotes,
                    after=eligible_day_quotes,
                    keys='筛选字段 Trddt、Markettype；行情键 Stkcd、Trddt',
                    reasons=(
                        f'保留 1998 至 {last_year} 年及市场代码 {MARKETS}。'
                        '此处统计指定日已读取的实际记录。'
                    ),
                    before_rows=stock_sample(original_quotes, stock_code),
                    after_rows=stock_sample(eligible_day_quotes, stock_code),
                    preview_entries=preview_entries,
                    stock_code=stock_code,
                )
                if stock_code is not None:
                    if stock_rows(original_quotes, stock_code).empty:
                        preview_entries.append((f'指定股票 {stock_code:06d} 无当天原始行情。', None))
                    elif stock_rows(eligible_day_quotes, stock_code).empty:
                        preview_entries.append((f'指定股票 {stock_code:06d} 当天未通过市场筛选。', None))

            calendar_quotes: pd.DataFrame = year_quotes.rename(
                columns={'Trddt': 'date'}
            ).drop(columns='year')
            calendar_quotes['date'] = pd.to_datetime(
                calendar_quotes['date'], format='%Y-%m-%d'
            )
            open_day_quotes: pd.DataFrame = (
                calendar_quotes.loc[calendar_quotes['date'].isin(trading_days)]
                .sort_values('date')
                .reset_index(drop=True)
            )
            del calendar_quotes
            if open_day_quotes.duplicated(['Stkcd', 'date']).any():
                raise ValueError(f'{quote_year} 年个股行情存在重复的股票和交易日')

            daily_quotes: pd.DataFrame = pd.merge_asof(
                open_day_quotes, share_flags, on='date', by='Stkcd'
            )
            del open_day_quotes
            # 有 B 股时用分别计价的总市值，缺失时用原总市值。
            daily_quotes['daily_total_cap'] = daily_quotes['Dsmvtl3'].where(
                daily_quotes['has_b_shares'].eq(True), daily_quotes['Dsmvtl2']
            )
            daily_quotes['daily_total_cap'] = (
                daily_quotes['daily_total_cap'].fillna(daily_quotes['Dsmvtl2'])
            )
            daily_quotes['daily_float_cap'] = daily_quotes['Dsmvosd'] + (
                daily_quotes['daily_total_cap'] - daily_quotes['Dsmvtll']
            ).clip(lower=0)  # 流通市值只加总市值相对基准的正差额。
            issue_price: pd.Series = daily_quotes['Stkcd'].map(
                listed_companies['Ipoprc']
            )
            listed_today: pd.Series = daily_quotes['date'].eq(
                daily_quotes['Stkcd'].map(listed_companies['Listdt'])
            ) & issue_price.gt(0)
            daily_quotes['offer_return'] = daily_quotes['Dretwd'].where(
                ~listed_today, daily_quotes['Clsprc'].div(issue_price) - 1
            )  # 上市当日发行价为正时，改用收盘价 ÷ 发行价 − 1。
            # 公开增发上市首日改用前一交易日收盘价，与国泰安日收益率保持一致。
            offering_listed_today: pd.Series = pd.MultiIndex.from_frame(
                daily_quotes[['Stkcd', 'date']]
            ).isin(
                pd.MultiIndex.from_frame(public_offerings[['Stkcd', 'ListedDate']])
            )
            daily_quotes['offer_return'] = daily_quotes['offer_return'].where(
                ~offering_listed_today,
                daily_quotes['Clsprc'].div(daily_quotes['PreClosePrice']) - 1,
            )
            if is_preview_year:
                cleaned_day_quotes: pd.DataFrame = daily_quotes.loc[
                    daily_quotes['date'].eq(preview_day)
                ]
                show_stage(
                    f'{quote_year} 年行情匹配交易日、股本和上市资料',
                    before=year_quotes,
                    after=daily_quotes,
                    keys=(
                        '交易日历按 date；股本按 Stkcd 向过去匹配最近 date；'
                        '上市资料按 Stkcd'
                    ),
                    reasons=(
                        '排除非交易日并检查股票日唯一性，保留停牌填充；'
                        '按匹配的股本口径调整市值，上市首日有有效招股价时重算收益率。'
                    ),
                    before_rows=stock_sample(eligible_day_quotes, stock_code),
                    after_rows=stock_sample(
                        cleaned_day_quotes, stock_code
                    )[
                        [
                            'Stkcd', 'date', 'Markettype', 'Filling', 'Dretwd',
                            'has_b_shares', 'daily_total_cap',
                            'daily_float_cap',
                            'offer_return',
                        ]
                    ],
                    preview_entries=preview_entries,
                    stock_code=stock_code,
                )
            yield int(quote_year), daily_quotes


def last_actual_trades(
    prior_trades: pd.DataFrame | None,
    daily_quotes: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    *,
    preview_entries: list[PreviewEntry] | None,
    stock_code: int | None,
) -> pd.DataFrame:
    """为每只股票保留截至给定日期最近的实际成交。"""
    trade_columns: list[str] = ['Stkcd', 'date', 'daily_float_cap']
    eligible_trades: pd.DataFrame = daily_quotes.loc[
        daily_quotes['Filling'].eq(0) & daily_quotes['date'].le(cutoff_date),
        trade_columns,
    ]
    if prior_trades is not None:
        eligible_trades = pd.concat(
            [prior_trades.reset_index(), eligible_trades], ignore_index=True
        )
    latest_trades: pd.DataFrame = (
        eligible_trades.sort_values('date')
        .drop_duplicates('Stkcd', keep='last')
        .set_index('Stkcd')
    )
    if preview_entries is not None:
        show_stage(
            f'截至 {cutoff_date.date()} 的最近实际成交',
            before=eligible_trades,
            after=latest_trades,
            keys='按 Stkcd 归组，date 决定最近一笔',
            reasons=(
                '合入以前年度保留的最近成交；本年只选截止日及之前的实际成交，'
                '每只股票取最后一行，供年末停牌市值回填。'
            ),
            before_rows=stock_sample(eligible_trades, stock_code),
            after_rows=stock_sample(latest_trades, stock_code).reset_index(),
            preview_entries=preview_entries,
            stock_code=stock_code,
        )
    return latest_trades


def form_portfolios(
    june_quotes: pd.DataFrame,
    december_quotes: pd.DataFrame,
    annual_reports: pd.DataFrame,
    share_structure: pd.DataFrame,
    industry_by_standard: dict[str, pd.DataFrame],
    trading_day_numbers: pd.Series,
    june_end: pd.Timestamp,
    december_end: pd.Timestamp,
    latest_december_trades: pd.DataFrame,
    *,
    preview_entries: list[PreviewEntry] | None,
    stock_code: int | None,
) -> pd.DataFrame:
    """计算六月规模组、年末特征组及两套固定六月权重。"""
    june_members: pd.DataFrame = (
        june_quotes.loc[june_quotes['daily_float_cap'].gt(0)]
        .set_index('Stkcd')
        .copy()
    )
    december_features: pd.DataFrame = december_quotes.set_index('Stkcd').copy()
    june_members['float_cap'] = june_members['daily_float_cap']  # 换组期内固定使用六月市值。
    june_members['total_cap'] = june_members['daily_total_cap']
    # 五因子可用截至换组日已披露的年末跨市场股本修正估值分母。
    december_features['value_cap3'] = december_features['daily_float_cap']
    year_end_date: pd.Timestamp = pd.Timestamp(june_end.year - 1, 12, 31)
    year_end_shares: pd.DataFrame = (
        share_structure.loc[
            share_structure['date'].eq(year_end_date)
            & share_structure['DeclareDate'].le(june_end)
        ]
        .set_index('Stkcd')
        .reindex(december_features.index)
    )
    cross_listed: pd.Series = december_features['cross_listed'].eq(
        True
    ) | year_end_shares['cross_listed'].eq(True)
    tradable_shares: pd.Series = year_end_shares['TradeSharesTotal']
    exact_float_cap: pd.Series = (
        tradable_shares.where(cross_listed & tradable_shares.gt(0))
        * december_features['Clsprc']
        / 1000  # 与日行情市值单位对齐。
    )
    december_features['value_cap5'] = exact_float_cap.fillna(
        december_features['daily_float_cap']
    )
    # 年末为填充记录时，有值则用最近非填充行情的市值回填。
    actual_trades: pd.DataFrame = latest_december_trades.reindex(
        december_features.index
    )
    trading_day_gap: pd.Series = trading_day_numbers.at[
        december_end
    ] - actual_trades['date'].map(trading_day_numbers)
    use_actual_trade: pd.Series = (
        december_features['Filling'].eq(1)
        & trading_day_gap.ge(0)
        & actual_trades['daily_float_cap'].notna()
    )
    cap_column: str
    for cap_column in ('value_cap3', 'value_cap5'):
        december_features[cap_column] = december_features[cap_column].mask(
            use_actual_trade, actual_trades['daily_float_cap']
        )

    june_main_board: pd.Series = june_members['Markettype'].isin(MAIN_BOARD)
    december_main_board: pd.Series = december_features['Markettype'].isin(
        MAIN_BOARD
    )
    if june_end < SME_MERGER:
        # 中小板股票只退出断点样本，满足其余条件时仍能入组。
        june_main_board &= ~june_members.index.to_series().between(2000, 3999)
        december_main_board &= ~december_features.index.to_series().between(
            2000, 3999
        )
    size_breakpoint: float = june_members.loc[
        june_main_board, 'float_cap'
    ].median()
    if pd.isna(size_breakpoint):
        raise ValueError(f'{june_end.date()} 没有可用于规模断点的主板市值')
    june_members['size_group'] = np.where(
        june_members['float_cap'].ge(size_breakpoint), 'B', 'S'
    )
    if preview_entries is not None:
        show_stage(
            f'{june_end.date()} 六月规模排序及固定权重',
            before=june_quotes,
            after=june_members,
            keys='六月截面以 Stkcd 为键；断点用主板流通市值',
            reasons=(
                f'六月流通市值须为正。主板流通市值中位数为 {size_breakpoint:g}，'
                '达到中位数归大盘，其余归小盘。'
            ),
            before_rows=stock_sample(june_quotes, stock_code)[
                [
                    'Stkcd', 'date', 'Markettype',
                    'daily_float_cap', 'daily_total_cap',
                ]
            ],
            after_rows=stock_sample(
                june_members, stock_code
            ).reset_index()[
                ['Stkcd', 'date', 'float_cap', 'total_cap', 'size_group']
            ],
            preview_entries=preview_entries,
            stock_code=stock_code,
        )
        if stock_code is not None and stock_rows(june_members, stock_code).empty:
            reason = (
                '六月末无行情' if stock_rows(june_quotes, stock_code).empty
                else '六月末流通市值缺失或非正'
            )
            preview_entries.append((f'指定股票 {stock_code:06d} 未进入六月规模截面，{reason}。', None))

    # 六月断点是交易日。非交易日公告映射至下一交易日时，筛选结果相同。
    available_reports: pd.DataFrame = annual_reports.loc[
        annual_reports['announced'].le(june_end)
    ].copy()
    is_financial: pd.Series = mark_financials(
        available_reports.assign(date=december_end), industry_by_standard
    )
    before_profit_change: bool = june_end.year < PROFIT_CHANGE.year
    profit_equity: pd.Series = available_reports['book'].where(
        available_reports['book'].ne(0)
        if before_profit_change
        else available_reports['book'].gt(0)
    )
    profitability: pd.Series = available_reports['operating_profit'].div(
        profit_equity  # 盈利能力 = 营业利润 ÷ 符合当期条件的账面权益。
    )
    if before_profit_change:
        available_reports['op'] = profitability.mask(is_financial)
    else:
        available_reports['op'] = profitability.mask(
            is_financial & available_reports['blank_financial_profit'], 0
        )
    if preview_entries is not None:
        show_stage(
            f'{june_end.date()} 换组可用年报与盈利能力',
            before=annual_reports,
            after=available_reports,
            keys='公告日不晚于六月换组日；行业按 Stkcd 和上年末 date 匹配',
            reasons=(
                '只取换组时已公开的上一财年年报。'
                '采用当期适用的权益条件与金融股盈利规则。'
            ),
            before_rows=stock_sample(annual_reports, stock_code),
            after_rows=stock_sample(available_reports, stock_code),
            preview_entries=preview_entries,
            stock_code=stock_code,
        )
        if stock_code is not None and stock_rows(available_reports, stock_code).empty:
            reason = (
                '缺少上一财年记录' if stock_rows(annual_reports, stock_code).empty
                else '公告日晚于换组日或缺失'
            )
            preview_entries.append((f'指定股票 {stock_code:06d} 无换组可用年报，{reason}。', None))
    december_features = december_features.join(
        available_reports.set_index('Stkcd')[['book', 'op', 'inv']],
        validate='one_to_one',
    )

    feature_name: str
    for feature_name, cap_column in (
        ('bm3', 'value_cap3'), ('bm5', 'value_cap5')
    ):
        december_features[feature_name] = december_features['book'].where(
            december_features['book'].gt(0)
        ).div(december_features[cap_column].where(
            december_features[cap_column].gt(0)
        ) * 1000)  # 将市值换算到与账面权益相同的单位。

    if preview_entries is not None:
        show_stage(
            f'{december_end.date()} 年末市值与特征排序值',
            before=december_quotes,
            after=december_features,
            keys='按 Stkcd 匹配年末股本、最近实际成交和可用年报',
            reasons=(
                '五因子按跨市场股本资料修正流通市值；'
                '年末停牌且有有效成交市值时回填。'
                '账面权益及相应市值为正才计算账面市值比。'
            ),
            before_rows=stock_sample(december_quotes, stock_code)[
                [
                    'Stkcd', 'date', 'Filling', 'Clsprc',
                    'daily_float_cap', 'cross_listed',
                ]
            ],
            after_rows=stock_sample(
                december_features, stock_code
            ).reset_index()[
                [
                    'Stkcd', 'value_cap3', 'value_cap5', 'book',
                    'bm3', 'bm5', 'op', 'inv',
                ]
            ],
            preview_entries=preview_entries,
            stock_code=stock_code,
        )

    feature_columns: tuple[str, ...] = ('bm3', 'bm5', 'op', 'inv')
    # 分组列保存低、中、高标签，原列保留排序数值。
    feature_group_columns = [f'{name}_group' for name in feature_columns]
    for feature_name in feature_columns:
        feature_values: pd.Series = december_features[feature_name]
        lower_breakpoint: float
        upper_breakpoint: float
        lower_breakpoint, upper_breakpoint = feature_values.loc[
            december_main_board
        ].quantile([0.30, 0.70])
        december_features[f'{feature_name}_group'] = pd.Series(
            np.select(
                [
                    feature_values.ge(upper_breakpoint),
                    feature_values.lt(lower_breakpoint),
                    feature_values.notna() & pd.notna(lower_breakpoint),
                ],
                ['H', 'L', 'M'],
                default='',
            ),
            index=feature_values.index,
        ).replace('', np.nan)
        if preview_entries is not None:
            preview_entries.append((
                f'  {feature_name} 的主板断点：'
                f'30% = {lower_breakpoint:g}，70% = {upper_breakpoint:g}', None,
            ))

    # 二分标签单独保存，等于中位数归高组，缺失值保留为空。
    for feature_name in FIVE_FACTOR_FEATURES:
        feature_values = december_features[feature_name]
        median_breakpoint = feature_values.loc[december_main_board].median()
        binary_column = f'{feature_name}_group_2'
        december_features[binary_column] = pd.Series(
            np.select(
                [feature_values.ge(median_breakpoint), feature_values.lt(median_breakpoint)],
                ['H', 'L'],
                default='',
            ),
            index=feature_values.index,
        ).replace('', np.nan)
        feature_group_columns.append(binary_column)
        if preview_entries is not None:
            preview_entries.append((
                f'  {feature_name} 的主板二分断点：中位数 = {median_breakpoint:g}', None,
            ))

    june_weight_columns: list[str] = ['size_group', *WEIGHTS.values()]
    june_weights: pd.DataFrame = june_members[june_weight_columns]
    formation_labels: pd.DataFrame = june_weights.join(
        december_features[feature_group_columns], how='inner'
    ).reset_index()
    if preview_entries is not None:
        show_stage(
            f'{june_end.date()} 六月换组最终标签（指定交易日实际采用）',
            before=june_weights,
            after=formation_labels,
            keys='六月规模、权重与上年末特征标签按 Stkcd 内连接',
            reasons=(
                '只保留两个截面都有的股票。主板 30% 和 70% 分位数用于三分标签，'
                '中位数用于二分标签。单项特征缺失时相应标签为空。'
            ),
            before_rows=stock_sample(june_weights, stock_code).reset_index(),
            after_rows=stock_sample(formation_labels, stock_code),
            preview_entries=preview_entries,
            stock_code=stock_code,
        )
        if (
            stock_code is not None
            and stock_rows(formation_labels, stock_code).empty
        ):
            preview_entries.append((
                f'指定股票 {stock_code:06d} 无本轮六月换组标签，须同时出现在六月末和上年末截面。',
                None,
            ))
    return formation_labels


# %% 06. 市值加权、组合收益与因子公式
def weighted_mean_by_group(
    observations: pd.DataFrame,
    group_columns: Sequence[str],
    return_column: str,
    weight_column: str,
    result_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """计算加权收益，并返回计算实际使用的观测掩码。"""
    needed_columns: list[str] = [*group_columns, return_column, weight_column]
    weighting_rows: pd.DataFrame = observations.loc[:, needed_columns].copy()
    weighting_rows[return_column] = pd.to_numeric(
        weighting_rows[return_column], errors='coerce'
    )
    weighting_rows[weight_column] = pd.to_numeric(
        weighting_rows[weight_column], errors='coerce'
    )
    # 收益缺失或市值权重缺失、非正时，该股票不进入分子和分母。
    valid_weights: pd.Series = (
        weighting_rows[return_column].notna()
        & weighting_rows[weight_column].notna()
        & weighting_rows[weight_column].gt(0)
    )
    eligible_rows: pd.DataFrame = weighting_rows.loc[valid_weights].copy()
    result_columns: list[str] = [
        *group_columns, result_column, 'n_stocks', 'sum_weight'
    ]
    if eligible_rows.empty:
        return pd.DataFrame(columns=result_columns), valid_weights

    eligible_rows['weighted_return'] = (
        eligible_rows[return_column] * eligible_rows[weight_column]
    )
    grouped_returns: pd.DataFrame = (
        eligible_rows.groupby(list(group_columns), observed=True, dropna=False)
        .agg(
            sum_weighted_return=('weighted_return', 'sum'),
            sum_weight=(weight_column, 'sum'),
            n_stocks=(return_column, 'count'),
        )
        .reset_index()
    )
    grouped_returns[result_column] = (  # 组收益 = Σ（个股收益 × 权重）÷ Σ权重。
        grouped_returns['sum_weighted_return'] / grouped_returns['sum_weight']
    )
    return grouped_returns.loc[:, result_columns], valid_weights


def make_ff_2x3_factors(
    group_returns: pd.DataFrame, feature_name: str
) -> pd.DataFrame:
    """由六组收益计算小盘减大盘和高特征组减低特征组。"""
    wide_returns: pd.DataFrame = group_returns.pivot_table(
        index='date',
        columns=['size_group', f'{feature_name}_group'],
        values='portfolio_return',
        aggfunc='first',
    )
    required_groups: tuple[tuple[str, str], ...] = (  # S/B 为小盘/大盘，L/M/H 为低/中/高。
        ('S', 'L'), ('S', 'M'), ('S', 'H'),
        ('B', 'L'), ('B', 'M'), ('B', 'H'),
    )
    group_key: tuple[str, str]
    for group_key in required_groups:
        if group_key not in wide_returns.columns:
            wide_returns[group_key] = pd.NA

    daily_spreads: pd.DataFrame = pd.DataFrame(index=wide_returns.index)
    daily_spreads[f'size_{feature_name}'] = (  # 小盘三组均值减大盘三组均值。
        (wide_returns[('S', 'L')] + wide_returns[('S', 'M')]
         + wide_returns[('S', 'H')]) / 3
        - (wide_returns[('B', 'L')] + wide_returns[('B', 'M')]
           + wide_returns[('B', 'H')]) / 3
    )
    daily_spreads[feature_name] = (  # 高特征组均值减低特征组均值。
        (wide_returns[('S', 'H')] + wide_returns[('B', 'H')]) / 2
        - (wide_returns[('S', 'L')] + wide_returns[('B', 'L')]) / 2
    )
    return daily_spreads.rename_axis('date')


def make_ff_2x2_factors(
    group_returns: pd.DataFrame, feature_name: str
) -> pd.DataFrame:
    """由同一项特征的四组收益计算规模差和特征差。"""
    group_column = f'{feature_name}_group_2'
    four_groups = pd.MultiIndex.from_product(
        [['S', 'B'], ['L', 'H']], names=['size_group', group_column],
    )
    wide_returns = group_returns.pivot(
        index='date', columns=['size_group', group_column], values='portfolio_return',
    ).reindex(columns=four_groups)
    small_low, small_high = wide_returns[('S', 'L')], wide_returns[('S', 'H')]
    big_low, big_high = wide_returns[('B', 'L')], wide_returns[('B', 'H')]
    return pd.DataFrame({
        f'size_{feature_name}': (small_low + small_high) / 2 - (big_low + big_high) / 2,
        feature_name: (small_high + big_high) / 2 - (small_low + big_low) / 2,
    }, index=wide_returns.index)


def make_ff_16_factors(group_returns: pd.DataFrame) -> pd.DataFrame:
    """四维联合分组后，每个因子对两侧各八组的等权收益作差。"""
    sixteen_groups = pd.MultiIndex.from_product(
        [['S', 'B'], ['L', 'H'], ['L', 'H'], ['L', 'H']],
        names=JOINT_GROUP_COLUMNS,
    )
    wide_returns = group_returns.pivot(
        index='date', columns=list(JOINT_GROUP_COLUMNS), values='portfolio_return',
    ).reindex(columns=sixteen_groups)
    factors = pd.DataFrame(index=wide_returns.index)
    for factor, group_column, long_label, short_label in (
        ('SMB', 'size_group', 'S', 'B'),
        ('HML', 'bm5_group_2', 'H', 'L'),
        ('RMW', 'op_group_2', 'H', 'L'),
        ('CMA', 'inv_group_2', 'L', 'H'),
    ):
        axis_labels = sixteen_groups.get_level_values(group_column)
        # 每一侧的八组都需有收益，整组缺失时不将其按零参与计算。
        factors[factor] = (
            wide_returns.loc[:, axis_labels == long_label].mean(axis=1, skipna=False)
            - wide_returns.loc[:, axis_labels == short_label].mean(axis=1, skipna=False)
        )
    return factors


def market_returns(
    daily_quotes: pd.DataFrame,
    previous_december_quotes: pd.DataFrame,
    trading_day_numbers: pd.Series,
    risk_free_rates: pd.Series,
    preview_day: pd.Timestamp | None,
    stock_code: int | None,
    preview_entries: list[PreviewEntry],
) -> pd.DataFrame:
    """按前一开市日市值加权市场收益，并计算市场风险溢价。"""
    market_columns: list[str] = [
        'Stkcd', 'date', 'Filling', 'offer_return',
        'daily_float_cap', 'daily_total_cap',
    ]
    market_quotes: pd.DataFrame = pd.concat(
        [
            previous_december_quotes[market_columns],
            daily_quotes[market_columns],
        ],
        ignore_index=True,
    ).sort_values(['Stkcd', 'date'])
    stock_codes: pd.Series = market_quotes['Stkcd']
    day_numbers: pd.Series = market_quotes['date'].map(trading_day_numbers)
    previous_day_exists: pd.Series = (
        stock_codes.eq(stock_codes.shift()) & day_numbers.diff().eq(1)
    )
    cap_column: str
    weight_column: str
    for cap_column, weight_column in (
        ('daily_float_cap', 'lag_float'), ('daily_total_cap', 'lag_total')
    ):
        current_cap: pd.Series = market_quotes[cap_column]
        # 前一开市日市值可来自停牌填充，无相邻记录时使用当日市值。
        market_quotes[weight_column] = current_cap.shift().where(
            previous_day_exists, current_cap
        )
    # 先取得前一开市日权重，再排除当天的填充收益记录。
    eligible_market_quotes: pd.DataFrame = market_quotes.loc[
        market_quotes['Filling'].eq(0)
        & market_quotes['date'].isin(risk_free_rates.index)
    ]
    del market_quotes
    if preview_day is not None:
        market_day_sample: pd.DataFrame = stock_sample(
            eligible_market_quotes.loc[
                eligible_market_quotes['date'].eq(preview_day)
            ],
            stock_code,
        ).copy()
        market_day_sample['权重来源'] = np.where(
            previous_day_exists.reindex(market_day_sample.index),
            '上一开市日',
            '当日回退',
        )
        show_stage(
            '市场收益的前一开市日权重与交易筛选',
            before=daily_quotes,
            after=eligible_market_quotes,
            keys='Stkcd 相同且交易日序号相差 1；收益按 date 汇总',
            reasons=(
                '先接上年十二月末行情并构造权重，再保留计算区间内的实际交易。'
                '没有相邻记录用当日市值，前一开市日停牌填充市值仍可为权重。'
            ),
            before_rows=stock_sample(
                daily_quotes.loc[
                    daily_quotes['date'].eq(preview_day), market_columns
                ],
                stock_code,
            ),
            after_rows=market_day_sample,
            preview_entries=preview_entries,
            stock_code=stock_code,
        )

    daily_market: pd.DataFrame = risk_free_rates.to_frame()
    weight_method: int
    for weight_method, weight_column in ((1, 'lag_float'), (2, 'lag_total')):
        market_column: str = f'Market{weight_method}'
        grouped_market: pd.DataFrame
        valid_weights: pd.Series
        grouped_market, valid_weights = weighted_mean_by_group(
            eligible_market_quotes, ['date'], 'offer_return',
            weight_column, market_column,
        )
        daily_market[market_column] = grouped_market.set_index('date')[
            market_column
        ]
        daily_market[f'RiskPremium{weight_method}'] = (
            daily_market[market_column] - daily_market['rf']
        )  # 市场风险溢价 = 市场收益 − 日无风险利率。
        if preview_day is not None:
            weight_sample: pd.DataFrame = stock_sample(
                eligible_market_quotes.loc[
                    eligible_market_quotes['date'].eq(preview_day),
                    ['Stkcd', 'date', 'offer_return', weight_column],
                ],
                stock_code,
            ).copy()
            weight_sample['参与加权'] = valid_weights.reindex(weight_sample.index)
            show_stage(
                f'市场组合收益（权重口径 {weight_method}）',
                before=eligible_market_quotes,
                after=grouped_market,
                keys='date；同一交易日股票汇总为一行',
                reasons=(
                    '排除收益率缺失、权重缺失或非正的观测，'
                    f'有效股票日观测 {int(valid_weights.sum()):,} 条。'
                    '加权市场收益减日度无风险利率得到风险溢价。'
                ),
                before_rows=weight_sample,
                after_rows=nearby_date_rows(grouped_market, preview_day),
                preview_entries=preview_entries,
                stock_code=stock_code,
            )
    return daily_market


def portfolio_returns(
    daily_quotes: pd.DataFrame,
    formation_labels: pd.DataFrame,
    preview_day: pd.Timestamp | None,
    stock_code: int | None,
    preview_entries: list[PreviewEntry],
) -> tuple[dict[tuple[int, int], pd.DataFrame], list[pd.DataFrame], list[pd.DataFrame]]:
    """按六月市值加权各组收益，计算因子并截取实际计算表。"""
    valid_quotes: pd.Series = (  # 原始收益用于筛选，修正后收益用于加权。
        daily_quotes['Filling'].eq(0) & daily_quotes['Dretwd'].notna()
    )
    labeled_quotes: pd.DataFrame = daily_quotes.loc[valid_quotes].merge(
        formation_labels, on='Stkcd', how='inner', validate='many_to_one'
    )
    exclude_profitability: pd.Series = (
        labeled_quotes['date'].lt(PROFIT_CHANGE) & labeled_quotes['financial']
    )
    labeled_quotes.loc[exclude_profitability, ['op_group', 'op_group_2']] = np.nan
    joint_input_columns = ['date', *JOINT_GROUP_COLUMNS, 'offer_return', *WEIGHTS.values()]
    joint_quotes = labeled_quotes[joint_input_columns].dropna(subset=list(JOINT_GROUP_COLUMNS))

    formation_stock: pd.DataFrame = pd.DataFrame()
    observed_stock: pd.DataFrame = pd.DataFrame()
    stock_exclusion = ''  # 指定股票未通过当日行情或换组标签筛选的原因。
    if preview_day is not None:
        source_day_quotes: pd.DataFrame = daily_quotes.loc[
            daily_quotes['date'].eq(preview_day)
        ]
        labeled_day_quotes: pd.DataFrame = labeled_quotes.loc[
            labeled_quotes['date'].eq(preview_day)
        ]
        show_stage(
            '个股行情连接对应六月换组标签',
            before=daily_quotes,
            after=labeled_quotes,
            keys='按 Stkcd 多对一内连接；行情仍以 Stkcd、date 唯一',
            reasons=(
                '保留实际交易且原日收益率有值的行情，再保留能匹配六月标签的股票。'
                '制度切换日前的金融股不参加盈利能力组合。'
            ),
            before_rows=stock_sample(source_day_quotes, stock_code)[
                [
                    'Stkcd', 'date', 'Filling', 'Dretwd',
                    'offer_return', 'financial',
                ]
            ],
            after_rows=stock_sample(labeled_day_quotes, stock_code)[
                [
                    'Stkcd', 'date', 'size_group',
                    'bm3_group', 'bm5_group', 'op_group', 'inv_group',
                    *JOINT_GROUP_COLUMNS[1:],
                    'float_cap', 'total_cap', 'offer_return',
                ]
            ],
            preview_entries=preview_entries,
            stock_code=stock_code,
        )
        if stock_code is not None:
            formation_stock = stock_rows(formation_labels, stock_code)
            observed_stock = stock_rows(labeled_day_quotes, stock_code)
            input_stock: pd.DataFrame = stock_rows(
                source_day_quotes, stock_code
            )
            eligible_stock: pd.Series = valid_quotes.reindex(input_stock.index)
            if input_stock.empty:
                stock_exclusion = '当日无行情'
            elif not eligible_stock.any():
                stock_exclusion = (
                    '当日行情为填充记录' if not input_stock['Filling'].eq(0).any()
                    else '原始日收益缺失'
                )
            elif formation_stock.empty:
                stock_exclusion = '没有本轮六月换组标签'
            if stock_exclusion:
                preview_entries.append((
                    f'指定股票 {stock_code:06d} 未进入日度特征组合，{stock_exclusion}。', None,
                ))

    model_parts: dict[tuple[int, int], list[pd.DataFrame]] = {
        key: [] for key in RESULT_KEYS
    }
    group_previews: list[pd.DataFrame] = []
    stock_group_previews: list[pd.DataFrame] = []
    if preview_day is not None:
        stock_labels_for_day: pd.DataFrame = (
            formation_stock if observed_stock.empty else observed_stock
        )
    weight_method: int
    weight_column: str
    for weight_method, weight_column in WEIGHTS.items():
        spread_parts: list[pd.DataFrame] = []
        for feature_name in ('bm3', 'bm5', 'op', 'inv'):
            group_column = f'{feature_name}_group'  # 本轮排序对应的分组标签列。
            feature_quotes: pd.DataFrame = labeled_quotes.loc[
                labeled_quotes[group_column].notna()
            ]
            group_returns: pd.DataFrame
            valid_weights: pd.Series
            group_returns, valid_weights = weighted_mean_by_group(
                feature_quotes, ['date', 'size_group', group_column],
                'offer_return', weight_column, 'portfolio_return',
            )
            daily_spreads: pd.DataFrame = make_ff_2x3_factors(
                group_returns, feature_name
            )
            spread_parts.append(daily_spreads)
            if preview_day is not None:
                day_groups: pd.DataFrame = (
                    group_returns.loc[group_returns['date'].eq(preview_day)]
                    .rename(columns={group_column: 'feature_group'})
                    .assign(weight_method=weight_method, signal=feature_name,
                            portfolio_type=0 if feature_name == 'bm3' else 1)
                )
                group_previews.append(day_groups)
                if not stock_labels_for_day.empty:
                    group_label = stock_labels_for_day[group_column].iat[0]
                    stock_size = stock_labels_for_day['size_group'].iat[0]
                    stock_group_returns = day_groups.loc[
                        day_groups['size_group'].eq(stock_size)
                        & day_groups['feature_group'].eq(group_label)
                    ]
                    stock_group: pd.DataFrame = (
                        stock_labels_for_day[['size_group', group_column]]
                        .rename(columns={group_column: 'feature_group'})
                        .assign(
                            date=preview_day, weight_method=weight_method,
                            signal=feature_name,
                            formation_feature_group=formation_stock[group_column].iat[0],
                            stock_weight=stock_labels_for_day[weight_column].iat[0],
                            stock_return=(
                                np.nan if observed_stock.empty
                                else observed_stock['offer_return'].iat[0]
                            ),
                        )
                    )
                    measure: str
                    for measure in (
                        'portfolio_return', 'n_stocks', 'sum_weight'
                    ):
                        stock_group[measure] = (
                            stock_group_returns[measure].iat[0]
                            if not stock_group_returns.empty
                            else np.nan
                        )
                    included = bool(valid_weights.reindex(
                        observed_stock.index, fill_value=False
                    ).any())
                    reason = stock_exclusion  # 明细仅在未参与加权时记录原因。
                    if not included and not reason:
                        if feature_name == 'op' and exclude_profitability.loc[observed_stock.index].any():
                            reason = '当日金融股不参加盈利能力组合'
                        elif pd.isna(group_label):
                            reason = '当日无该项分组标签'
                        elif pd.isna(stock_group['stock_return'].iat[0]):
                            reason = '加权用收益缺失'
                        else:
                            reason = '该口径六月市值权重缺失或非正'
                    stock_group['included'] = included
                    stock_group['exclusion_reason'] = reason
                    stock_group_previews.append(stock_group)

        feature_spreads: pd.DataFrame = pd.concat(spread_parts, axis=1)
        three_factors: pd.DataFrame = pd.DataFrame({
            'SMB': feature_spreads['size_bm3'], 'HML': feature_spreads['bm3'],
        })
        five_factors: pd.DataFrame = pd.DataFrame({
            'SMB': feature_spreads[['size_bm5', 'size_op', 'size_inv']].mean(
                axis=1, skipna=False  # 三种排序的规模差都有效才取均值。
            ),
            'HML': feature_spreads['bm5'],
            'RMW': feature_spreads['op'],
            'CMA': -feature_spreads['inv'],  # 投资因子为低投资减高投资。
        })
        model_parts[(3, 0)].append(three_factors.add_suffix(str(weight_method)))
        model_parts[(5, 1)].append(five_factors.add_suffix(str(weight_method)))

        # 两两交叉时，各项特征使用自己的有效股票样本。
        binary_spreads = []
        for feature_name in FIVE_FACTOR_FEATURES:
            group_column = f'{feature_name}_group_2'
            group_returns, _ = weighted_mean_by_group(
                labeled_quotes.loc[labeled_quotes[group_column].notna()],
                ['date', 'size_group', group_column],
                'offer_return', weight_column, 'portfolio_return',
            )
            binary_spreads.append(make_ff_2x2_factors(group_returns, feature_name))
            if preview_day is not None:
                group_previews.append(
                    group_returns.loc[group_returns['date'].eq(preview_day)]
                    .rename(columns={group_column: 'feature_group'})
                    .assign(weight_method=weight_method, signal=feature_name, portfolio_type=2)
                )
        binary_returns = pd.concat(binary_spreads, axis=1)
        five_factors_2x2 = pd.DataFrame({
            'SMB': binary_returns[['size_bm5', 'size_op', 'size_inv']].mean(
                axis=1, skipna=False
            ),
            'HML': binary_returns['bm5'],
            'RMW': binary_returns['op'],
            'CMA': -binary_returns['inv'],
        })
        model_parts[(5, 2)].append(five_factors_2x2.add_suffix(str(weight_method)))

        # 四维联合分组沿用同一套二分标签，只使用标签齐全的股票。
        joint_group_returns, _ = weighted_mean_by_group(
            joint_quotes, ['date', *JOINT_GROUP_COLUMNS],
            'offer_return', weight_column, 'portfolio_return',
        )
        five_factors_16 = make_ff_16_factors(joint_group_returns)
        model_parts[(5, 3)].append(five_factors_16.add_suffix(str(weight_method)))
        if preview_day is not None:
            group_previews.append(
                joint_group_returns.loc[joint_group_returns['date'].eq(preview_day)]
                .assign(weight_method=weight_method, portfolio_type=3)
            )

        if preview_day is not None:
            display_model_factors: pd.DataFrame = pd.concat([
                three_factors.add_suffix('_三因子'),
                five_factors.add_suffix('_五因子'),
            ], axis=1).reset_index()
            show_stage(
                f'特征收益差组合为三因子与五因子（权重口径 {weight_method}）',
                before=feature_spreads,
                after=display_model_factors,
                keys='交易日 date；三因子与五因子按各自公式计算',
                reasons=(
                    '五因子规模因子取三种排序所得规模收益差的均值，三者都须有效。'
                    '投资因子取低投资组减高投资组。'
                ),
                before_rows=nearby_date_rows(
                    feature_spreads.reset_index(), preview_day
                ),
                after_rows=nearby_date_rows(
                    display_model_factors, preview_day
                ),
                preview_entries=preview_entries,
            )
    model_results = {
        key: pd.concat(model_tables, axis=1)
        for key, model_tables in model_parts.items()
    }
    return model_results, group_previews, stock_group_previews


# %% 07. 逐年计算并追踪指定交易日
trace_formation_year: int = trace_date.year - int(trace_date.month < 7)
if trace_stock_code is None:
    print(f'\n预览交易日：{trace_date.date()}；采用 {trace_formation_year} 年六月换组')
else:
    print(
        f'\n预览交易日：{trace_date.date()}；股票 {trace_stock_code:06d}；'
        f'采用 {trace_formation_year} 年六月换组'
    )

yearly_factors: dict[tuple[int, int], list[pd.DataFrame]] = {
    key: [] for key in RESULT_KEYS
}
prior_labels: pd.DataFrame | None = None
previous_december: pd.DataFrame | None = None
last_december_trades: pd.DataFrame | None = None  # 每股截至上年末的最近非填充行情。
covered_trade_dates: pd.DatetimeIndex = pd.DatetimeIndex([])
group_preview_parts: list[pd.DataFrame] = []
stock_group_preview_parts: list[pd.DataFrame] = []
# 三组预览只保存指定日期、换组期和股票附近的少量样例。
quote_previews: list[PreviewEntry] = []
formation_previews: list[PreviewEntry] = []
return_previews: list[PreviewEntry] = []
market_preview_table = pd.DataFrame()  # 指定日附近的市场收益、无风险利率及风险溢价。

quote_year: int
daily_quotes: pd.DataFrame
for quote_year, daily_quotes in read_daily_years(
    input_dir, sample_end.year, trading_day_numbers.index, shares, companies,
    offerings, trace_date, trace_stock_code, quote_previews,
):
    december_end: pd.Timestamp = month_ends.get((quote_year, 12), pd.NaT)
    december_quotes: pd.DataFrame = daily_quotes.loc[
        daily_quotes['date'].eq(december_end)
    ]
    year_risk_free: pd.Series = risk_free_rates.loc[
        risk_free_rates.index.year == quote_year
    ]
    # 起始年前一年的六月分组供首年上半年使用。
    if (
        quote_year >= sample_start.year - 1
        and previous_december is not None
        and last_december_trades is not None
    ):
        june_end: pd.Timestamp = month_ends.get((quote_year, 6), pd.NaT)
        need_formation: bool = (
            quote_year < sample_end.year or sample_end.month >= 7
        )
        current_labels: pd.DataFrame | None = None
        if need_formation:
            june_quotes: pd.DataFrame = daily_quotes.loc[
                daily_quotes['date'].eq(june_end)
            ]
            if june_quotes.empty:
                raise ValueError(f'{quote_year} 年组合缺少六月末行情')
            annual_reports: pd.DataFrame = financials.loc[
                financials['year'].eq(quote_year - 1)
            ]
            current_labels = form_portfolios(
                june_quotes, previous_december, annual_reports, shares,
                industry, trading_day_numbers, june_end,
                month_ends.at[(quote_year - 1, 12)],
                last_december_trades,
                preview_entries=(
                    formation_previews if quote_year == trace_formation_year else None
                ),
                stock_code=trace_stock_code,
            )

        if not year_risk_free.empty:
            print(f'计算 {quote_year} 年日度因子', flush=True)
            selected_quotes: pd.DataFrame = daily_quotes.loc[
                daily_quotes['date'].isin(year_risk_free.index)
            ].copy()
            has_trade: pd.Series = (
                selected_quotes['Filling'].eq(0)
                & selected_quotes['Dretwd'].notna()
            )
            covered_trade_dates = covered_trade_dates.union(pd.DatetimeIndex(
                selected_quotes.loc[has_trade, 'date'].unique()
            ))
            selected_quotes['financial'] = mark_financials(
                selected_quotes.loc[
                    selected_quotes['date'].lt(PROFIT_CHANGE)
                    & selected_quotes['Filling'].eq(0)
                ],
                industry,
            ).reindex(selected_quotes.index).eq(True)

            year_preview_day: pd.Timestamp | None = (
                trace_date if quote_year == trace_date.year else None
            )
            if year_preview_day is not None:
                selected_day_rows: pd.DataFrame = stock_sample(
                    selected_quotes.loc[
                        selected_quotes['date'].eq(trace_date)
                    ],
                    trace_stock_code,
                )[['Stkcd', 'date', 'Filling', 'Dretwd', 'financial']].copy()
                selected_day_rows['计入日期覆盖'] = has_trade.reindex(
                    selected_day_rows.index
                )
                show_stage(
                    '限定目标交易日区间并补充金融行业标记',
                    before=daily_quotes,
                    after=selected_quotes,
                    keys='date 匹配目标交易日；行业按 Stkcd、date 向过去匹配',
                    reasons=(
                        '只交给当年请求的交易日。盈利规则变更前对实际交易匹配行业。'
                        '实际成交且原收益有值的观测用于检查日期覆盖。'
                    ),
                    before_rows=stock_sample(
                        daily_quotes.loc[daily_quotes['date'].eq(trace_date)],
                        trace_stock_code,
                    )[['Stkcd', 'date', 'Filling', 'Dretwd']],
                    after_rows=selected_day_rows,
                    preview_entries=quote_previews,
                    stock_code=trace_stock_code,
                )
            year_market: pd.DataFrame = market_returns(
                daily_quotes, previous_december, trading_day_numbers,
                year_risk_free, year_preview_day, trace_stock_code, return_previews,
            )
            if year_preview_day is not None:
                year_market_table = year_market.reset_index()
                market_preview_table = nearby_date_rows(
                    year_market_table, trace_date
                ).copy()
            year_portfolios: dict[tuple[int, int], list[pd.DataFrame]] = {
                key: [] for key in RESULT_KEYS
            }
            # 当年上半年沿用上一轮标签，下半年使用当年六月标签。
            second_half: bool
            effective_labels: pd.DataFrame | None
            for second_half, effective_labels in (
                (False, prior_labels), (True, current_labels)
            ):
                half_quotes: pd.DataFrame = selected_quotes.loc[
                    selected_quotes['date'].dt.month.ge(7).eq(second_half)
                ]
                if half_quotes.empty:
                    continue
                if effective_labels is None:
                    raise ValueError(f'{quote_year} 年的日度收益缺少对应六月分组')
                half_preview_day: pd.Timestamp | None = (
                    trace_date
                    if year_preview_day is not None
                    and (trace_date.month >= 7) == second_half
                    else None
                )
                half_factors: dict[tuple[int, int], pd.DataFrame]
                half_group_preview: list[pd.DataFrame]
                half_stock_preview: list[pd.DataFrame]
                (
                    half_factors, half_group_preview, half_stock_preview
                ) = portfolio_returns(
                    half_quotes, effective_labels,
                    half_preview_day, trace_stock_code, return_previews,
                )
                group_preview_parts.extend(half_group_preview)
                stock_group_preview_parts.extend(half_stock_preview)
                half_key: tuple[int, int]
                half_table: pd.DataFrame
                for half_key, half_table in half_factors.items():
                    year_portfolios[half_key].append(half_table)

            for key in RESULT_KEYS:
                year_feature_factors: pd.DataFrame = pd.concat(
                    year_portfolios[key]
                )
                year_factor_table: pd.DataFrame = year_market.join(
                    year_feature_factors, validate='one_to_one'
                ).rename_axis('date').reset_index()
                yearly_factors[key].append(year_factor_table)
                if year_preview_day is not None:
                    show_stage(
                        f'{quote_year} 年市场收益与{RESULT_NAMES[key]}组合收益合并',
                        before=year_market_table,
                        after=year_factor_table,
                        keys='date 一对一左连接市场与特征因子',
                        reasons=(
                            '保留市场侧请求交易日，特征因子对应日期或组合不足时'
                            '保留缺失。'
                        ),
                        before_rows=market_preview_table,
                        after_rows=nearby_date_rows(
                            year_factor_table, trace_date
                        ),
                        preview_entries=return_previews,
                    )
        prior_labels = current_labels

    # 无请求交易日的历史年份也更新十二月行情和最近实际成交。
    if not december_quotes.empty:
        previous_december = december_quotes
        last_december_trades = last_actual_trades(
            last_december_trades, daily_quotes, december_end,
            preview_entries=(
                formation_previews if quote_year == trace_formation_year - 1 else None
            ),
            stock_code=trace_stock_code,
        )


# %% 07a. 查看指定日行情清理前后
show_preview_entries(quote_previews)


# %% 07b. 查看年末市值、可用年报和六月换组标签
show_preview_entries(formation_previews)


# %% 07c. 查看市场权重、当日入组与因子合并
show_preview_entries(return_previews)


# %% 08. 检查日期覆盖并合并逐日因子
TRACE_MODEL_NAMES: Final[dict[int, str]] = {3: '三因子', 5: '五因子'}
TRACE_WEIGHT_NAMES: Final[dict[int, str]] = {1: '流通市值', 2: '总市值'}
TRACE_FEATURE_NAMES: Final[dict[str, str]] = {
    'bm3': '三因子账面市值比',
    'bm5': '五因子账面市值比',
    'op': '盈利能力',
    'inv': '投资增长',
}

missing_dates: pd.DatetimeIndex = pd.DatetimeIndex(
    requested_trading_dates
).difference(covered_trade_dates)
if not missing_dates.empty:
    raise ValueError(
        f'原始行情缺少 {len(missing_dates)} 个交易日，'
        f'首个为 {missing_dates[0].date()}'
    )

results_by_method: dict[tuple[int, int], pd.DataFrame] = {}
model_year_tables: list[pd.DataFrame]
for result_key, model_year_tables in yearly_factors.items():
    result_model, _ = result_key
    formal_columns: list[str] = [
        'date', 'rf', *factor_return_columns(result_model)
    ]
    # 正式结果与普通版同列同序，每个交易日一行。
    combined_factors = pd.concat(
        [table.loc[:, formal_columns] for table in model_year_tables], ignore_index=True
    ).sort_values('date', ignore_index=True)
    results_by_method[result_key] = combined_factors
    trace_year_factors: pd.DataFrame = model_year_tables[0]
    annual_factors: pd.DataFrame
    for annual_factors in model_year_tables:
        if annual_factors['date'].eq(trace_date).any():
            trace_year_factors = annual_factors
            break

    result_model_name: str = RESULT_NAMES[result_key]
    show_stage(
        f'{result_model_name}分年拼接',
        before=trace_year_factors,
        after=combined_factors,
        keys='交易日 date。分年表沿行拼接，逐年核对交易日覆盖。',
        reasons=(
            f'处理前展示追踪日所在的分年表。汇总 {len(model_year_tables)} 张'
            f'分年表，正式结果保留 {len(formal_columns)} 列并按交易日排序。'
        ),
        before_rows=nearby_date_rows(
            trace_year_factors.loc[:, formal_columns], trace_date
        ),
        after_rows=nearby_date_rows(
            combined_factors, trace_date
        ),
    )
    exact_factors = combined_factors.loc[combined_factors['date'].eq(trace_date)]
    print(f'\n{trace_date.date()} 的最终{result_model_name}，收益为小数')
    print(exact_factors.to_string(index=False, na_rep='—'))

# 保留原先查看三因子和 2×3 五因子的入口。
results = {3: results_by_method[(3, 0)], 5: results_by_method[(5, 1)]}


# %% 09. 查看指定交易日各组及追踪股票的组合收益
def label_group_preview(table: pd.DataFrame) -> pd.DataFrame:
    """为组合预览副本加上中文组名和列名。"""
    labels: pd.DataFrame = table.copy()
    labels['weight_method'] = labels['weight_method'].map(TRACE_WEIGHT_NAMES)
    labels['signal'] = labels['signal'].map(TRACE_FEATURE_NAMES)
    labels['size_group'] = labels['size_group'].map({'S': '小盘', 'B': '大盘'})
    group_names: dict[str, str] = {'L': '低', 'M': '中', 'H': '高'}
    labels['feature_group'] = labels['feature_group'].map(group_names)
    if 'included' in labels:
        labels['included'] = labels['included'].map({True: '是', False: '否'})
        labels['formation_feature_group'] = labels[
            'formation_feature_group'
        ].map(group_names)
    return labels.rename(
        columns={
            'date': '交易日',
            'weight_method': '加权',
            'signal': '排序特征',
            'size_group': '规模组',
            'feature_group': '特征组',
            'formation_feature_group': '六月原特征组',
            'n_stocks': '股票数',
            'sum_weight': '权重合计',
            'portfolio_return': '组合收益率（小数）',
            'included': '该股参与加权',
            'stock_weight': '该股六月市值权重',
            'stock_return': '该股收益率（小数）',
            'exclusion_reason': '未参与原因',
        }
    )


group_preview_table: pd.DataFrame = pd.DataFrame()
binary_group_preview: pd.DataFrame = pd.DataFrame()  # 两套权重的 2×2 组合明细。
joint_group_preview: pd.DataFrame = pd.DataFrame()  # 两套权重的 16 组组合明细。
if group_preview_parts:
    observed_all_groups: pd.DataFrame = pd.concat(
        group_preview_parts, ignore_index=True
    )
    observed_groups = observed_all_groups.loc[
        observed_all_groups['portfolio_type'].isin([0, 1]),
        ['date', 'weight_method', 'signal', 'size_group', 'feature_group',
         'n_stocks', 'sum_weight', 'portfolio_return'],
    ]
    group_keys: list[str] = [
        'weight_method', 'signal', 'size_group', 'feature_group'
    ]
    group_grid_keys: pd.MultiIndex = pd.MultiIndex.from_product(  # 两种权重 × 四项特征 × 六组。
        [
            list(WEIGHTS), list(TRACE_FEATURE_NAMES),
            ['S', 'B'], ['L', 'M', 'H'],
        ],
        names=group_keys,
    )
    group_grid: pd.DataFrame = (
        observed_groups.set_index(group_keys)
        [['n_stocks', 'sum_weight', 'portfolio_return']]
        .reindex(group_grid_keys)
        .reset_index()
    )
    # 空格没有有效股票及权重，收益继续显示为缺失。
    group_grid['n_stocks'] = group_grid['n_stocks'].fillna(0).astype(int)
    group_grid['sum_weight'] = group_grid['sum_weight'].fillna(0)
    group_grid.insert(0, 'date', trace_date)
    group_preview_table = label_group_preview(group_grid)
    show_stage(
        '整理指定日的四种排序特征组合',
        before=observed_groups,
        after=group_preview_table,
        keys='交易日、加权口径、排序特征、规模组、特征组。',
        reasons='按两种权重补齐六格。空组股票数和权重显示为零，收益缺失。',
        before_rows=label_group_preview(observed_groups),
    )
    print(f'\n{trace_date.date()} 的全部组合格')
    with pd.option_context('display.unicode.east_asian_width', True):
        print(group_preview_table.to_string(index=False, na_rep='—'))

    # 补齐二分法的理论格数。股票数与权重无观察时为零，组合收益仍为空。
    group_stats = ['n_stocks', 'sum_weight', 'portfolio_return']
    binary_grid = pd.MultiIndex.from_product(
        [list(WEIGHTS), FIVE_FACTOR_FEATURES, ['S', 'B'], ['L', 'H']],
        names=group_keys,
    )
    binary_group_preview = (
        observed_all_groups.loc[observed_all_groups['portfolio_type'].eq(2)]
        .set_index(group_keys)[group_stats].reindex(binary_grid).reset_index()
    )
    joint_keys = ['weight_method', *JOINT_GROUP_COLUMNS]
    joint_grid = pd.MultiIndex.from_product(
        [list(WEIGHTS), ['S', 'B'], ['L', 'H'], ['L', 'H'], ['L', 'H']],
        names=joint_keys,
    )
    joint_group_preview = (
        observed_all_groups.loc[observed_all_groups['portfolio_type'].eq(3)]
        .set_index(joint_keys)[group_stats].reindex(joint_grid).reset_index()
    )
    for group_preview in (binary_group_preview, joint_group_preview):
        group_preview.insert(0, 'date', trace_date)
        group_preview['n_stocks'] = group_preview['n_stocks'].fillna(0).astype(int)
        group_preview['sum_weight'] = group_preview['sum_weight'].fillna(0)
    binary_group_preview = label_group_preview(binary_group_preview)
    joint_group_preview['weight_method'] = joint_group_preview['weight_method'].map(
        TRACE_WEIGHT_NAMES
    )
    joint_group_preview['size_group'] = joint_group_preview['size_group'].map({
        'S': '小盘', 'B': '大盘',
    })
    for group_column in JOINT_GROUP_COLUMNS[1:]:
        joint_group_preview[group_column] = joint_group_preview[group_column].map({
            'L': '低', 'H': '高',
        })
    joint_group_preview = joint_group_preview.rename(columns={
        'date': '交易日', 'weight_method': '加权', 'size_group': '规模组',
        'bm5_group_2': '账面市值比组', 'op_group_2': '盈利能力组',
        'inv_group_2': '投资组', 'n_stocks': '股票数', 'sum_weight': '权重合计',
        'portfolio_return': '组合收益率（小数）',
    })
    with pd.option_context('display.unicode.east_asian_width', True):
        print(f'\n{trace_date.date()} 五因子（2×2）的全部组合格')
        print(binary_group_preview.to_string(index=False, na_rep='—'))
        print(f'\n{trace_date.date()} 五因子（2×2×2×2）的全部组合格')
        print(joint_group_preview.to_string(index=False, na_rep='—'))

if trace_stock_code is not None:
    print(f'\n{trace_date.date()} 股票 {trace_stock_code:06d} 的对应组合')
    if stock_group_preview_parts:
        print('当日未进入组合时，可查看六月原分组和未参与原因。')
        exact_stock_groups: pd.DataFrame = pd.concat(
            stock_group_preview_parts, ignore_index=True
        )
        with pd.option_context('display.unicode.east_asian_width', True):
            print(label_group_preview(exact_stock_groups).to_string(
                index=False, na_rep='—'
            ))
    else:
        print('该股无组合明细，可在 07a 和 07c 单元查看当日筛选原因。')


# %% 10. 按交易日及区间对照国泰安公布的日度因子
def comparison_metrics(
    comparison_tables: dict[tuple[int, int], pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """按区间计算同日配对的误差、相关性和配对交易日数。"""
    metric_rows: list[dict[str, object]] = []
    model: int
    comparison_table: pd.DataFrame
    factor_name: str
    weight_method: int
    for (model, method), comparison_table in comparison_tables.items():
        selected_dates: pd.DataFrame = comparison_table.loc[
            comparison_table['date'].between(start, end)
        ]
        if selected_dates.empty:
            continue
        for factor_name in FACTORS[model]:
            for weight_method in WEIGHTS:
                factor_column: str = f'{factor_name}{weight_method}'
                calculated: pd.Series = selected_dates[f'{factor_column}_calc']
                reference_column: str = f'{factor_column}_official'
                reference: pd.Series = selected_dates[reference_column]
                difference: pd.Series = selected_dates[f'{factor_column}_bps']
                metric_rows.append({
                    '模型': TRACE_MODEL_NAMES[model],
                    '组合方式': FIVE_FACTOR_METHODS.get(method, '2×3'),
                    '因子': FACTOR_NAMES[factor_name],
                    '加权': TRACE_WEIGHT_NAMES[weight_method],
                    '配对交易日': int(difference.count()),
                    '官方有效日数': int(reference.notna().sum()),
                    '官方有值自算缺失日数': int((reference.notna() & calculated.isna()).sum()),
                    '自算有值官方缺失日数': int((calculated.notna() & reference.isna()).sum()),
                    '相关系数': calculated.corr(reference),
                    '均方根误差（基点）': np.sqrt(difference.pow(2).mean()),
                    '平均绝对误差（基点）': difference.abs().mean(),
                    '平均偏差（基点）': difference.mean(),
                })
    return pd.DataFrame(metric_rows)


factor_comparison_tables: dict[tuple[int, int], pd.DataFrame] = {}
daily_factor_table: pd.DataFrame
for comparison_key, daily_factor_table in results_by_method.items():
    comparison_model, comparison_method = comparison_key
    official_factor_table: pd.DataFrame = official[comparison_key]
    official_sample: pd.DataFrame = official_factor_table.loc[
        official_factor_table['date'].between(sample_start, sample_end)
    ]
    matched_factors: pd.DataFrame = daily_factor_table.merge(
        official_sample,
        on='date',
        how='outer',
        suffixes=('_calc', '_official'),
        validate='one_to_one',
    )
    compared_column: str
    compared_columns: list[str] = factor_return_columns(comparison_model)
    for compared_column in compared_columns:
        matched_factors[f'{compared_column}_bps'] = (
            matched_factors[f'{compared_column}_calc']
            - matched_factors[f'{compared_column}_official']
        ) * 10_000  # 复算减官方，收益小数转为基点。
    factor_comparison_tables[comparison_key] = matched_factors

    sample_factor: str = 'SMB1' if comparison_method in (2, 3) else 'RiskPremium1'
    sample_factor_name: str = FACTOR_NAMES[sample_factor[:-1]]
    reference_sample_columns: list[str] = [
        'date',
        f'{sample_factor}_calc',
        f'{sample_factor}_official',
        f'{sample_factor}_bps',
    ]
    show_stage(
        f'{RESULT_NAMES[comparison_key]}对照发布值',
        before=daily_factor_table,
        after=matched_factors,
        keys='匹配同一市场、因子模型和组合类型，按交易日 date 一对一外连接。',
        reasons=(
            f'所选区间发布表有 {len(official_sample):,} 行、'
            f'{official_sample.shape[1]} 列。保留两边出现的交易日，'
            f'任一方缺值时保留缺失。样例以流通市值加权的{sample_factor_name}'
            '展示复算值、官方值和基点差值。'
        ),
        before_rows=nearby_date_rows(
            daily_factor_table.loc[:, ['date', sample_factor]], trace_date
        ),
        after_rows=nearby_date_rows(
            matched_factors.loc[:, reference_sample_columns], trace_date
        ).rename(columns={
            'date': '交易日',
            f'{sample_factor}_calc': '复算值（小数）',
            f'{sample_factor}_official': '官方值（小数）',
            f'{sample_factor}_bps': '差值（基点）',
        }),
    )

comparisons: dict[str, pd.DataFrame] = {}
period_title: str
period_start: pd.Timestamp
period_end: pd.Timestamp
for period_title, period_start, period_end in PERIODS:
    comparison_start: pd.Timestamp = max(sample_start, period_start)
    comparison_end: pd.Timestamp = min(sample_end, period_end)
    if comparison_start > comparison_end:
        continue
    period_comparison: pd.DataFrame = comparison_metrics(
        factor_comparison_tables, comparison_start, comparison_end
    )
    if not period_comparison.empty:
        comparisons[period_title] = period_comparison
        print(
            f'\n{period_title}  {comparison_start.date()}'
            f' 至 {comparison_end.date()}'
        )
        with pd.option_context('display.unicode.east_asian_width', True):
            print(period_comparison.to_string(
                index=False, float_format='{:.6f}'.format
            ))
