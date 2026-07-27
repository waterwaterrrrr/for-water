"""
季度动态 ETF 多因子轮动策略
===========================

运行环境：BigQuant AIStudio
运行方式：直接运行本文件，或在 Notebook 中执行：
    %run runbacket_quarterly_etf_v30.py

策略约束：
1. 数据池固定为：
       DataSource('etf_pool_quarterly_volume_min_100m_U').read()
2. 数据池字段：
       year_Q、s_info_windcode、季度平均成交额
3. 每个交易日只能从该交易日对应季度的数据池中选择 ETF。
4. 每日计算多因子得分，原则上持有前 5 名。
5. 原持仓仍位于前 7 名时优先保留，避免临界排名造成频繁换仓。
6. 可选启用大模型，按月使用历史已知数据校准因子权重。
7. 使用 M.bigtrader.v30 输出平台原生回测结果和图表。

说明：
- 本文件不查询 cn_fund_basic_info，也不使用 day_trading 字段。
- BigTrader 使用 product_type="股票"，ETF 按证券账户方式回测，
  避免当前环境基金基础表字段不完整造成的初始化错误。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Set

import numpy as np
import pandas as pd

from bigmodule import M
from bigquant import dai


@dataclass(frozen=True)
class StrategyConfig:
    start_date: str = "2023-01-01"
    end_date: str = "2026-06-30"

    pool_datasource: str = "etf_pool_quarterly_volume_min_100m_U"
    pool_quarter_column: str = "year_Q"
    pool_instrument_column: str = "s_info_windcode"
    pool_amount_column: str = "季度平均成交额"
    pool_effective_lag_quarters: int = 0

    holding_count: int = 5
    rank_buffer: int = 2
    max_single_weight: float = 0.30
    cash_buffer: float = 0.01
    weight_drift_threshold: float = 0.08

    minimum_average_amount_20: float = 10_000_000.0

    market_ma_window: int = 120
    target_volatility: float = 0.18
    defensive_exposure: float = 0.35
    stop_loss: float = 0.12

    capital_base: float = 1_000_000.0
    buy_cost: float = 0.0003
    sell_cost: float = 0.0003
    minimum_commission: float = 0.0
    slippage_rate: float = 0.0005

    winsor_lower: float = 0.02
    winsor_upper: float = 0.98

    llm_enabled: bool = False
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-5-mini"
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_timeout_seconds: int = 30
    llm_completed_quarters_lookback: int = 4
    llm_max_weight_change: float = 0.08

    benchmark: str = "沪深300指数"
    volume_limit: float = 1.0


CFG = StrategyConfig()

BASE_FACTOR_WEIGHTS: Dict[str, float] = {
    "momentum_20": 0.18,
    "momentum_60": 0.22,
    "momentum_120": 0.16,
    "trend_strength": 0.12,
    "low_volatility": 0.12,
    "downside_control": 0.08,
    "liquidity": 0.06,
    "short_reversal": 0.06,
}

FACTOR_COLUMNS = list(BASE_FACTOR_WEIGHTS)
RETURN_COLUMNS = [f"ret_lag_{i}" for i in range(20)]


def to_dataframe(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if hasattr(data, "df"):
        result = data.df()
        if isinstance(result, pd.DataFrame):
            return result.copy()
    if hasattr(data, "to_pandas"):
        result = data.to_pandas()
        if isinstance(result, pd.DataFrame):
            return result.copy()
    return pd.DataFrame(data)


def read_datasource(datasource_id: str) -> pd.DataFrame:
    errors: List[str] = []

    runtime_datasource = globals().get("DataSource")
    if callable(runtime_datasource):
        try:
            return to_dataframe(runtime_datasource(datasource_id).read())
        except Exception as exc:
            errors.append(f"DataSource: {type(exc).__name__}: {exc}")

    if hasattr(dai, "DataSource"):
        try:
            return to_dataframe(dai.DataSource(datasource_id).read())
        except Exception as exc:
            errors.append(f"dai.DataSource: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        f"无法读取数据池 {datasource_id!r}。\n" + "\n".join(errors)
    )


def normalize_quarter(value: Any) -> str:
    if pd.isna(value):
        return ""

    text = (
        str(value)
        .strip()
        .upper()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
    )

    if "Q" in text:
        left, right = text.split("Q", 1)
        year = "".join(ch for ch in left if ch.isdigit())
        quarter = "".join(ch for ch in right if ch.isdigit())
        if len(year) == 4 and quarter[:1] in {"1", "2", "3", "4"}:
            return f"{year}Q{quarter[0]}"

    digits = "".join(ch if ch.isdigit() else " " for ch in text).split()
    if len(digits) >= 2 and len(digits[0]) == 4 and digits[1][:1] in {"1", "2", "3", "4"}:
        return f"{digits[0]}Q{digits[1][0]}"

    return text


def load_quarterly_pool(cfg: StrategyConfig) -> pd.DataFrame:
    raw = read_datasource(cfg.pool_datasource)

    required = {
        cfg.pool_quarter_column,
        cfg.pool_instrument_column,
        cfg.pool_amount_column,
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(
            f"数据池缺少字段：{sorted(missing)}；实际字段：{list(raw.columns)}"
        )

    pool = pd.DataFrame(
        {
            "pool_quarter": raw[cfg.pool_quarter_column].map(normalize_quarter),
            "instrument": (
                raw[cfg.pool_instrument_column]
                .astype(str)
                .str.strip()
                .str.upper()
            ),
            "quarter_average_amount": pd.to_numeric(
                raw[cfg.pool_amount_column],
                errors="coerce",
            ),
        }
    )

    pool = pool[
        pool["pool_quarter"].str.match(r"^\d{4}Q[1-4]$")
        & pool["instrument"].ne("")
        & pool["instrument"].ne("NAN")
    ]

    pool = (
        pool.dropna(subset=["quarter_average_amount"])
        .drop_duplicates(["pool_quarter", "instrument"], keep="last")
        .sort_values(
            ["pool_quarter", "quarter_average_amount", "instrument"],
            ascending=[True, False, True],
        )
        .reset_index(drop=True)
    )

    if pool.empty:
        raise ValueError("季度 ETF 数据池为空。")

    return pool


QUARTERLY_POOL = load_quarterly_pool(CFG)
POOL_INSTRUMENTS = sorted(QUARTERLY_POOL["instrument"].unique())


def sql_in_list(values: Sequence[str]) -> str:
    return ", ".join(
        "'" + str(value).replace("'", "''") + "'"
        for value in values
    )


POOL_IN_SQL = sql_in_list(POOL_INSTRUMENTS)

print(
    f"季度数据池读取完成：{QUARTERLY_POOL['pool_quarter'].nunique()} 个季度，"
    f"{len(POOL_INSTRUMENTS)} 只不重复 ETF。"
)


RETURN_LAG_SQL = ",\n        ".join(
    "ret_1 AS ret_lag_0"
    if lag == 0
    else f"m_lag(ret_1, {lag}) AS ret_lag_{lag}"
    for lag in range(20)
)

FACTOR_SQL = f"""
WITH base AS (
    SELECT
        instrument,
        date,
        adjust_factor,
        pre_close,
        open,
        high,
        low,
        close,
        volume,
        amount,
        deal_number,
        change_ratio,

        close / m_lag(close, 1) - 1 AS ret_1,
        m_avg(close, 20) AS ma_20,
        m_avg(close, 60) AS ma_60,
        m_avg(amount, 20) AS average_amount_20

    FROM cn_fund_bar1d

    WHERE
        instrument IN ({POOL_IN_SQL})
        AND open > 0
        AND close > 0
        AND volume >= 0
        AND amount >= 0
),

factors AS (
    SELECT
        instrument,
        date,
        close,

        close / m_lag(close, 20) - 1 AS momentum_20,
        close / m_lag(close, 60) - 1 AS momentum_60,
        close / m_lag(close, 120) - 1 AS momentum_120,

        (close / ma_20 - 1)
        + (ma_20 / ma_60 - 1) AS trend_strength,

        -m_stddev(ret_1, 20) * sqrt(252.0) AS low_volatility,

        -sqrt(
            m_avg(
                CASE WHEN ret_1 < 0 THEN ret_1 * ret_1 ELSE 0 END,
                60
            ) * 252.0
        ) AS downside_control,

        ln(1 + average_amount_20) AS liquidity,
        -(close / m_lag(close, 5) - 1) AS short_reversal,

        m_stddev(ret_1, 20) * sqrt(252.0) AS annual_volatility_20,
        average_amount_20,

        {RETURN_LAG_SQL}

    FROM base
)

SELECT *
FROM factors
ORDER BY date, instrument
"""

m1 = M.input_features_dai.v30(
    mode="SQL",
    sql=FACTOR_SQL,
    extract_data=False,
    m_name="m1",
)

m2 = M.extract_data_dai.v20(
    sql=m1.data,
    start_date=CFG.start_date,
    start_date_bound_to_trading_date=True,
    end_date=CFG.end_date,
    end_date_bound_to_trading_date=True,
    before_start_days=420,
    keep_before=True,
    debug=False,
    m_name="m2",
)


def date_pool_quarter(date: Any, lag_quarters: int) -> str:
    period = pd.Timestamp(date).to_period("Q") - int(lag_quarters)
    return f"{period.year}Q{period.quarter}"


def normalize_weights(weights: Mapping[str, float]) -> Dict[str, float]:
    cleaned = {
        factor: max(0.0, float(weights.get(factor, 0.0)))
        for factor in FACTOR_COLUMNS
    }
    total = sum(cleaned.values())
    if total <= 0:
        return BASE_FACTOR_WEIGHTS.copy()
    return {factor: value / total for factor, value in cleaned.items()}


def historical_factor_ic(history: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}

    for factor in FACTOR_COLUMNS:
        daily_ic: List[float] = []

        for _, group in history.groupby("date", sort=False):
            pair = group[[factor, "forward_return_20"]].dropna()
            if len(pair) < 5:
                continue

            factor_rank = pair[factor].rank(method="average")
            return_rank = pair["forward_return_20"].rank(method="average")
            ic = factor_rank.corr(return_rank)

            if pd.notna(ic):
                daily_ic.append(float(ic))

        if daily_ic:
            mean_ic = float(np.mean(daily_ic))
            std_ic = float(np.std(daily_ic, ddof=1)) if len(daily_ic) > 1 else 0.0
            icir = mean_ic / std_ic if std_ic > 0 else 0.0
        else:
            mean_ic = 0.0
            icir = 0.0

        result[factor] = {
            "mean_ic": mean_ic,
            "icir": icir,
            "observations": len(daily_ic),
        }

    return result


def request_llm_weights(
    signal_date: pd.Timestamp,
    candidate: pd.DataFrame,
    cfg: StrategyConfig,
) -> Dict[str, float]:
    if not cfg.llm_enabled:
        return BASE_FACTOR_WEIGHTS.copy()

    api_key = os.getenv(cfg.llm_api_key_env, "").strip()
    if not api_key:
        return BASE_FACTOR_WEIGHTS.copy()

    current_quarter = signal_date.to_period("Q")
    learning_start = (
        current_quarter - cfg.llm_completed_quarters_lookback
    ).start_time.normalize()

    history = candidate[
        (candidate["date"] >= learning_start)
        & (candidate["date"] <= signal_date)
        & (candidate["forward_end_date"] <= signal_date)
    ].copy()

    if history.empty:
        return BASE_FACTOR_WEIGHTS.copy()

    daily_market = (
        candidate[candidate["date"] <= signal_date]
        .groupby("date", sort=True)
        .agg(
            market_index=("market_index", "first"),
            asset_count=("instrument", "nunique"),
            breadth=("momentum_120", lambda x: float((x > 0).mean())),
        )
    )
    market_return = daily_market["market_index"].pct_change().dropna()

    summary = {
        "signal_date": str(signal_date.date()),
        "learning_start": str(pd.Timestamp(learning_start).date()),
        "asset_count": int(daily_market["asset_count"].iloc[-1]),
        "market_return_20d": float((1 + market_return.tail(20)).prod() - 1),
        "market_return_60d": float((1 + market_return.tail(60)).prod() - 1),
        "market_volatility_20d": float(
            market_return.tail(20).std() * np.sqrt(252)
        ),
        "market_breadth": float(daily_market["breadth"].iloc[-1]),
        "factor_statistics": historical_factor_ic(history),
        "base_weights": BASE_FACTOR_WEIGHTS,
        "maximum_absolute_change": cfg.llm_max_weight_change,
    }

    payload = {
        "model": cfg.llm_model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你负责ETF多因子权重校准。"
                    "只根据历史统计调整权重，不输出证券代码或交易指令。"
                    "返回JSON，格式为：{\"weights\": {因子名: 数值}}。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(summary, ensure_ascii=False),
            },
        ],
    }

    try:
        import requests

        response = requests.post(
            cfg.llm_base_url.rstrip("/") + "/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=cfg.llm_timeout_seconds,
        )
        response.raise_for_status()

        proposed = json.loads(
            response.json()["choices"][0]["message"]["content"]
        ).get("weights", {})

        bounded: Dict[str, float] = {}
        for factor, base in BASE_FACTOR_WEIGHTS.items():
            value = float(proposed.get(factor, base))
            bounded[factor] = min(
                base + cfg.llm_max_weight_change,
                max(0.0, base - cfg.llm_max_weight_change, value),
            )

        return normalize_weights(bounded)

    except Exception as exc:
        print(
            f"{signal_date.date()} 大模型校准失败，使用基础权重："
            f"{type(exc).__name__}"
        )
        return BASE_FACTOR_WEIGHTS.copy()


def winsor_zscore(series: pd.Series, cfg: StrategyConfig) -> pd.Series:
    lower = series.quantile(cfg.winsor_lower)
    upper = series.quantile(cfg.winsor_upper)
    clipped = series.clip(lower=lower, upper=upper)

    std = clipped.std(ddof=0)
    if pd.isna(std) or std <= 0:
        return pd.Series(0.0, index=series.index)

    return (clipped - clipped.mean()) / std


def build_signal_data(
    extracted_data: Any,
    quarterly_pool: pd.DataFrame,
    cfg: StrategyConfig,
) -> pd.DataFrame:
    data = to_dataframe(extracted_data)

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["instrument"] = (
        data["instrument"].astype(str).str.strip().str.upper()
    )
    data = data.dropna(subset=["date", "instrument", "close"])
    data = data.sort_values(["instrument", "date"]).reset_index(drop=True)

    grouped = data.groupby("instrument", sort=False)
    data["forward_return_20"] = (
        grouped["close"].shift(-20) / data["close"] - 1
    )
    data["forward_end_date"] = grouped["date"].shift(-20)

    data["pool_quarter"] = data["date"].map(
        lambda date: date_pool_quarter(
            date,
            cfg.pool_effective_lag_quarters,
        )
    )

    active = data.merge(
        quarterly_pool[
            ["pool_quarter", "instrument", "quarter_average_amount"]
        ],
        on=["pool_quarter", "instrument"],
        how="inner",
        validate="many_to_one",
    )

    market = (
        active.groupby("date", sort=True)["close"]
        .mean()
        .rename("market_index")
        .to_frame()
    )
    market["market_ma"] = market["market_index"].rolling(
        cfg.market_ma_window,
        min_periods=max(20, cfg.market_ma_window // 2),
    ).mean()

    active = active.merge(
        market.reset_index(),
        on="date",
        how="left",
        validate="many_to_one",
    )

    required = [
        *FACTOR_COLUMNS,
        "annual_volatility_20",
        "average_amount_20",
        *RETURN_COLUMNS,
    ]

    candidate = active[
        active["average_amount_20"] >= cfg.minimum_average_amount_20
    ].dropna(subset=required).copy()

    if candidate.empty:
        raise ValueError(
            "季度池匹配后没有可排名的 ETF，请检查日期、代码和历史长度。"
        )

    candidate["month"] = candidate["date"].dt.to_period("M").astype(str)

    monthly_weights: Dict[str, Dict[str, float]] = {}
    for month, month_data in candidate.groupby("month", sort=True):
        first_date = pd.Timestamp(month_data["date"].min())
        monthly_weights[month] = request_llm_weights(
            first_date,
            candidate,
            cfg,
        )

    candidate["score"] = 0.0

    for factor in FACTOR_COLUMNS:
        z_column = f"{factor}_z"
        candidate[z_column] = candidate.groupby(
            "date",
            group_keys=False,
        )[factor].transform(lambda x: winsor_zscore(x, cfg))

        weight_map = {
            month: weights[factor]
            for month, weights in monthly_weights.items()
        }
        factor_weight = candidate["month"].map(weight_map).fillna(
            BASE_FACTOR_WEIGHTS[factor]
        )
        candidate["score"] += candidate[z_column] * factor_weight

    candidate = candidate.sort_values(
        ["date", "score", "instrument"],
        ascending=[True, False, True],
    )
    candidate["rank"] = candidate.groupby("date").cumcount() + 1

    candidate = candidate[
        candidate["rank"] <= cfg.holding_count + cfg.rank_buffer
    ].copy()

    result = candidate[
        [
            "date",
            "pool_quarter",
            "instrument",
            "score",
            "rank",
            "annual_volatility_20",
            "market_index",
            "market_ma",
            *RETURN_COLUMNS,
        ]
    ].copy()

    result = result[
        (result["date"] >= pd.Timestamp(cfg.start_date))
        & (result["date"] <= pd.Timestamp(cfg.end_date))
    ]

    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    result = result.sort_values(["date", "rank", "instrument"]).reset_index(
        drop=True
    )

    if result.empty:
        raise ValueError("回测区间内没有生成交易信号。")

    print(
        f"信号生成完成：{result['date'].nunique()} 个交易日，"
        f"{result['instrument'].nunique()} 只 ETF。"
    )

    return result


EXTRACTED_DATA = m2.data.read()
SIGNAL_DATA = build_signal_data(EXTRACTED_DATA, QUARTERLY_POOL, CFG)


def dataframe_to_datasource(frame: pd.DataFrame):
    if hasattr(dai.DataSource, "write_bdb"):
        return dai.DataSource.write_bdb(frame)

    runtime_datasource = globals().get("DataSource")
    if runtime_datasource is not None and hasattr(
        runtime_datasource,
        "write_df",
    ):
        return runtime_datasource.write_df(frame)

    if hasattr(dai.DataSource, "write_df"):
        return dai.DataSource.write_df(frame)

    raise RuntimeError("当前环境不支持将 DataFrame 写入临时 DataSource。")


SIGNAL_DATASOURCE = dataframe_to_datasource(SIGNAL_DATA)


def cap_weights(
    weights: pd.Series,
    maximum_weight: float,
) -> pd.Series:
    result = weights.clip(lower=0).copy()
    if result.sum() <= 0:
        return result

    result /= result.sum()

    for _ in range(20):
        over = result > maximum_weight
        if not over.any():
            break

        excess = (result[over] - maximum_weight).sum()
        result[over] = maximum_weight

        under = ~over
        available = result[under].sum()
        if not under.any() or available <= 0:
            break

        result[under] += excess * result[under] / available

    if result.sum() > 0:
        result /= result.sum()

    return result


def select_targets(
    today: pd.DataFrame,
    held: Set[str],
    stopped: Set[str],
    cfg: StrategyConfig,
) -> List[str]:
    ranked = (
        today[~today["instrument"].isin(stopped)]
        .sort_values(["rank", "instrument"])
        ["instrument"]
        .tolist()
    )

    retained = [
        instrument
        for instrument in ranked
        if instrument in held and instrument not in stopped
    ][: cfg.holding_count]

    return (
        retained
        + [instrument for instrument in ranked if instrument not in retained]
    )[: cfg.holding_count]


def target_weights(
    today: pd.DataFrame,
    selected: Sequence[str],
    cfg: StrategyConfig,
) -> Dict[str, float]:
    if not selected:
        return {}

    rows = today.set_index("instrument").reindex(list(selected))

    volatility = pd.to_numeric(
        rows["annual_volatility_20"],
        errors="coerce",
    ).replace(0, np.nan)

    inverse_volatility = (1 / volatility).replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0)

    if inverse_volatility.sum() <= 0:
        raw = pd.Series(1 / len(selected), index=selected)
    else:
        raw = inverse_volatility / inverse_volatility.sum()

    weights = cap_weights(raw, cfg.max_single_weight)
    exposure = 1.0

    market_index = pd.to_numeric(rows["market_index"], errors="coerce").dropna()
    market_ma = pd.to_numeric(rows["market_ma"], errors="coerce").dropna()

    if (
        not market_index.empty
        and not market_ma.empty
        and market_index.iloc[0] < market_ma.iloc[0]
    ):
        exposure = min(exposure, cfg.defensive_exposure)

    returns = rows[RETURN_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    ).to_numpy(dtype=float)

    portfolio_return = np.nanmean(returns, axis=0)
    realized_volatility = np.nanstd(portfolio_return, ddof=1) * np.sqrt(252)

    if np.isfinite(realized_volatility) and realized_volatility > 0:
        exposure *= min(1.0, cfg.target_volatility / realized_volatility)

    scale = float(np.clip(exposure, 0, 1)) * (1 - cfg.cash_buffer)

    return {
        instrument: float(weight * scale)
        for instrument, weight in weights.items()
    }


def position_quantity(position: Any) -> float:
    for field in ("current_qty", "amount", "quantity"):
        value = getattr(position, field, None)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return 0.0


def position_cost(position: Any) -> float:
    for field in ("cost_price", "avg_price", "cost_basis", "avg_cost"):
        value = getattr(position, field, None)
        if value is not None:
            try:
                value = float(value)
                if value > 0:
                    return value
            except (TypeError, ValueError):
                pass
    return 0.0


def portfolio_value(context: Any) -> float:
    try:
        return float(context.get_portfolio_value())
    except Exception:
        pass

    portfolio = getattr(context, "portfolio", None)
    for field in ("portfolio_value", "total_value", "total_equity"):
        value = getattr(portfolio, field, None)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass

    return 0.0


def current_price(data: Any, instrument: str) -> float:
    try:
        return float(data.current(instrument, "close"))
    except Exception:
        return float("nan")


# @param(id="m4", name="initialize")
def m4_initialize_bigquant_run(context):
    from bigtrader.finance.commission import PerOrder

    context.set_commission(
        PerOrder(
            buy_cost=CFG.buy_cost,
            sell_cost=CFG.sell_cost,
            min_cost=CFG.minimum_commission,
        )
    )

    try:
        context.set_slippage_value(
            slippage_type=2,
            slippage_value=CFG.slippage_rate,
        )
    except Exception:
        pass

    context.holding_num = CFG.holding_count
    context.data = context.data.copy()
    context.data["date"] = context.data["date"].astype(str).str[:10]

    context.signal_by_date = {
        date: group.sort_values(["rank", "instrument"]).reset_index(drop=True)
        for date, group in context.data.groupby("date", sort=False)
    }


# @param(id="m4", name="before_trading_start")
def m4_before_trading_start_bigquant_run(context, data):
    pass


# @param(id="m4", name="handle_tick")
def m4_handle_tick_bigquant_run(context, tick):
    pass


# @param(id="m4", name="handle_data")
def m4_handle_data_bigquant_run(context, data):
    date = data.current_dt.strftime("%Y-%m-%d")
    today = context.signal_by_date.get(date)

    if today is None or today.empty:
        return

    positions = context.get_account_positions() or {}
    position_map = {
        str(instrument): position
        for instrument, position in positions.items()
    }

    quantities = {
        instrument: position_quantity(position)
        for instrument, position in position_map.items()
    }
    held = {
        instrument
        for instrument, quantity in quantities.items()
        if quantity > 0
    }

    stopped: Set[str] = set()
    for instrument in held:
        cost = position_cost(position_map[instrument])
        price = current_price(data, instrument)

        if (
            cost > 0
            and np.isfinite(price)
            and price > 0
            and price / cost - 1 <= -CFG.stop_loss
        ):
            stopped.add(instrument)

    selected = select_targets(today, held, stopped, CFG)
    targets = target_weights(today, selected, CFG)
    target_set = set(targets)

    total_value = portfolio_value(context)
    current_weights: Dict[str, float] = {}

    for instrument in held | target_set:
        price = current_price(data, instrument)
        quantity = quantities.get(instrument, 0.0)

        if total_value > 0 and quantity > 0 and np.isfinite(price) and price > 0:
            current_weights[instrument] = quantity * price / total_value
        else:
            current_weights[instrument] = 0.0

    rebalance = held != target_set or bool(stopped)

    if not rebalance:
        rebalance = any(
            abs(current_weights.get(instrument, 0.0) - weight)
            >= CFG.weight_drift_threshold
            for instrument, weight in targets.items()
        )

    if not rebalance:
        return

    for instrument in sorted((held - target_set) | stopped):
        context.order_target_percent(instrument, 0)

    for instrument, weight in sorted(targets.items()):
        if (
            quantities.get(instrument, 0.0) <= 0
            or abs(current_weights.get(instrument, 0.0) - weight)
            >= CFG.weight_drift_threshold
        ):
            context.order_target_percent(instrument, float(weight))


# @param(id="m4", name="handle_trade")
def m4_handle_trade_bigquant_run(context, trade):
    pass


# @param(id="m4", name="handle_order")
def m4_handle_order_bigquant_run(context, order):
    pass


# @param(id="m4", name="after_trading")
def m4_after_trading_bigquant_run(context, data):
    pass


m5 = M.bigtrader.v30(
    data=SIGNAL_DATASOURCE,
    start_date=CFG.start_date,
    end_date=CFG.end_date,

    initialize=m4_initialize_bigquant_run,
    before_trading_start=m4_before_trading_start_bigquant_run,
    handle_tick=m4_handle_tick_bigquant_run,
    handle_data=m4_handle_data_bigquant_run,
    handle_trade=m4_handle_trade_bigquant_run,
    handle_order=m4_handle_order_bigquant_run,
    after_trading=m4_after_trading_bigquant_run,

    capital_base=CFG.capital_base,
    frequency="daily",
    product_type="股票",

    rebalance_period_type="交易日",
    rebalance_period_days="1",
    rebalance_period_roll_forward=True,

    backtest_engine_mode="标准模式",
    before_start_days=0,
    volume_limit=CFG.volume_limit,

    order_price_field_buy="open",
    order_price_field_sell="open",

    benchmark=CFG.benchmark,
    plot_charts=True,
    debug=False,
    backtest_only=False,
    m_name="m5",
)
