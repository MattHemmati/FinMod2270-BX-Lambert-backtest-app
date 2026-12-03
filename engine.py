"""Standalone financial engine and live API loader for the Lambert Family Mandate.

Reproduces the backtest engine, live market data pipeline (Yahoo Finance & FRED),
performance statistics, switch-by-switch attribution, TOB sensitivity, and client
objectives scorecard from ``Lambert_backtest.ipynb`` without global state mutation.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Authoritative baseline constants (Lambert_backtest.ipynb Section 1)
# ---------------------------------------------------------------------------
DEFAULT_START = "2006-01-01"
DEFAULT_END = "2025-12-31"

DEFAULT_INITIAL_WEALTH = 1_200_000.0
DEFAULT_W_EQUITY = 0.35
DEFAULT_W_BONDS = 0.55
DEFAULT_W_CASH = 0.10
DEFAULT_BAND_LOW = 0.30
DEFAULT_BAND_HIGH = 0.40
DEFAULT_REBALANCE_MONTHS: tuple[int, ...] = (3, 6, 9, 12)

DEFAULT_WITHDRAWAL = 40_000.0
DEFAULT_WITHDRAWAL_MONTH = 9
DEFAULT_N_WITHDRAWALS = 14
DEFAULT_DURATION = 4.0
DEFAULT_W_SPY = 0.60
DEFAULT_W_EFA = 0.40

DEFAULT_WITHHOLDING_TAX = 0.30
DEFAULT_CGT_RATE = 0.10
DEFAULT_CGT_EXEMPTION = 20_000.0
DEFAULT_TOB_BONDS = 0.0012
DEFAULT_TOB_DIST = 0.0012
DEFAULT_TOB_ACC = 0.0012

TOB_CAPS: dict[float, float] = {
    0.0012: 1_300.0,
    0.0035: 1_600.0,
    0.0132: 4_000.0,
}

TOB_REGIME_LABELS: dict[float, str] = {
    0.0012: "0.12% — EEA Non-Belgian",
    0.0035: "0.35% — Non-EEA",
    0.0132: "1.32% — Belgian FSMA-Registered",
}

FRED_SERIES: dict[str, str] = {
    "y10": "IRLTLT01BEM156N",
    "r3m": "IR3TIB01EZM156N",
    "hicp": "CP0000BEM086NEST",
}


# ---------------------------------------------------------------------------
# Live API data fetching (Yahoo Finance & FRED)
# ---------------------------------------------------------------------------
def _read_fred_csv(series_id: str, start: str, end: str) -> pd.Series:
    """Fetch a single monthly series from FRED's public CSV endpoint."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, index_col=0, parse_dates=True, na_values=["."])
    s = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    s.name = series_id
    return s.loc[start:end]


def _fetch_fred_series(
    series_ids: Mapping[str, str],
    start: str,
    end: str,
    fred_api_key: str | None = None,
) -> tuple[dict[str, pd.Series], str]:
    """Retrieve FRED series via fredapi when a key works, else public CSV."""
    key = (fred_api_key or "").strip()
    if key:
        try:
            from fredapi import Fred

            fred = Fred(api_key=key)
            fetched: dict[str, pd.Series] = {}
            for col_name, sid in series_ids.items():
                s = fred.get_series(
                    sid, observation_start=start, observation_end=end
                )
                if getattr(s.index, "tz", None) is not None:
                    s.index = s.index.tz_localize(None)
                fetched[col_name] = pd.to_numeric(s, errors="coerce")
            return fetched, "FRED API"
        except Exception:
            pass

    fetched_csv = {
        col_name: _read_fred_csv(sid, start=start, end=end)
        for col_name, sid in series_ids.items()
    }
    return fetched_csv, "FRED Public CSV"


def build_monthly_returns(
    raw: pd.DataFrame,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    w_spy: float = DEFAULT_W_SPY,
    w_efa: float = DEFAULT_W_EFA,
    duration: float = DEFAULT_DURATION,
) -> pd.DataFrame:
    """Convert raw monthly price/yield/CPI levels into no-look-ahead simple returns."""
    spy_tr = raw["SPY_tr"].pct_change()
    spy_px = raw["SPY_px"].pct_change()
    efa_tr = raw["EFA_tr"].pct_change()
    efa_px = raw["EFA_px"].pct_change()
    fx_factor = raw["EURUSD"].shift(1) / raw["EURUSD"]
    y = raw["y10"] / 100.0
    r3 = raw["r3m"] / 100.0

    data = pd.DataFrame(index=raw.index)
    data["eq_tr"] = (1.0 + w_spy * spy_tr + w_efa * efa_tr) * fx_factor - 1.0
    data["eq_pr"] = (1.0 + w_spy * spy_px + w_efa * efa_px) * fx_factor - 1.0
    data["eq_div"] = data["eq_tr"] - data["eq_pr"]
    data["bd_int"] = y.shift(1) / 12.0
    data["bd_price"] = -duration * (y - y.shift(1)) / (1.0 + y.shift(1))
    data["cs_int"] = r3.shift(1) / 12.0
    data["rf"] = data["cs_int"]
    data["infl"] = raw["hicp"].pct_change()

    data = data.loc[start:end].copy()
    return data


def load_market_data(
    fred_api_key: str | None = None,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Download Yahoo Finance & FRED data and return (monthly_returns, raw_levels, meta)."""
    download_start = (
        pd.Timestamp(start) - pd.DateOffset(months=1)
    ).strftime("%Y-%m-%d")
    download_end = (
        pd.Timestamp(end) + pd.DateOffset(days=1)
    ).strftime("%Y-%m-%d")

    tickers = ["SPY", "EFA", "EURUSD=X"]
    df = yf.download(
        tickers,
        start=download_start,
        end=download_end,
        interval="1mo",
        auto_adjust=False,
        group_by="column",
        progress=False,
    )
    if df.empty:
        raise RuntimeError("Yahoo Finance returned an empty dataset.")

    prices_tr = df["Adj Close"]
    prices = df["Close"]
    if getattr(prices_tr.index, "tz", None) is not None:
        prices_tr = prices_tr.tz_localize(None)
    if getattr(prices.index, "tz", None) is not None:
        prices = prices.tz_localize(None)

    fred_dict, fred_source = _fetch_fred_series(
        FRED_SERIES, start=download_start, end=end, fred_api_key=fred_api_key
    )

    raw = pd.DataFrame(
        {
            "SPY_tr": prices_tr["SPY"],
            "SPY_px": prices["SPY"],
            "EFA_tr": prices_tr["EFA"],
            "EFA_px": prices["EFA"],
            "EURUSD": prices["EURUSD=X"],
            "y10": fred_dict["y10"],
            "r3m": fred_dict["r3m"],
            "hicp": fred_dict["hicp"],
        }
    )
    raw.index = raw.index.to_period("M").to_timestamp()
    raw = raw.groupby(level=0).last().loc[download_start:end]

    if not raw.notna().all().all():
        missing = raw.isna().sum().to_dict()
        raise ValueError(f"Missing values detected in raw market data: {missing}")

    data = build_monthly_returns(raw, start=start, end=end)
    if not data.notna().all().all():
        missing_ret = data.isna().sum().to_dict()
        raise ValueError(
            f"Missing values detected in monthly return data: {missing_ret}"
        )

    meta = {
        "fred_source": fred_source,
        "n_raw_rows": int(len(raw)),
        "n_months": int(len(data)),
        "start_date": data.index[0].strftime("%b %Y"),
        "end_date": data.index[-1].strftime("%b %Y"),
    }
    return data, raw, meta


# ---------------------------------------------------------------------------
# Core simulation functions (exact parity with Section 3 of the notebook)
# ---------------------------------------------------------------------------
def tob_tax(
    amount: float,
    rate: float,
    tob_caps: Mapping[float, float] | None = None,
) -> float:
    """Belgian stock-exchange tax (TOB) on one trade, with per-transaction cap."""
    if amount <= 0 or rate <= 0:
        return 0.0
    caps = TOB_CAPS if tob_caps is None else tob_caps
    return float(min(amount * rate, caps.get(rate, np.inf)))


def sell_equity(E: float, basis: float, amount: float) -> tuple[float, float, float]:
    """Sell ``amount`` EUR of an asset at average cost.

    Returns (new_value, new_cost_basis, realised_gain).
    """
    amount = min(amount, E)
    if amount <= 0 or E <= 0:
        return E, basis, 0.0
    basis_sold = amount * basis / E
    return E - amount, basis - basis_sold, amount - basis_sold


def pay_from_cash(
    B: float, basis_B: float, C: float, amount: float
) -> tuple[float, float, float, float]:
    """Pay a tax or cost from cash; if cash runs out, sell bonds for the rest."""
    C = C - amount
    gain_B = 0.0
    if C < 0:
        B, basis_B, gain_B = sell_equity(B, basis_B, -C)
        C = 0.0
    return B, basis_B, C, gain_B


def backtest(
    data: pd.DataFrame,
    accumulating: bool = False,
    bands: bool = False,
    smart_withdrawals: bool = False,
    harvest: bool = False,
    taxes: bool = True,
    tob_acc: float = DEFAULT_TOB_ACC,
    pay_initial_tob: bool = True,
    *,
    initial_wealth: float = DEFAULT_INITIAL_WEALTH,
    w_equity: float = DEFAULT_W_EQUITY,
    w_bonds: float = DEFAULT_W_BONDS,
    w_cash: float = DEFAULT_W_CASH,
    band_low: float = DEFAULT_BAND_LOW,
    band_high: float = DEFAULT_BAND_HIGH,
    rebalance_months: Iterable[int] = DEFAULT_REBALANCE_MONTHS,
    withdrawal: float = DEFAULT_WITHDRAWAL,
    withdrawal_month: int = DEFAULT_WITHDRAWAL_MONTH,
    n_withdrawals: int = DEFAULT_N_WITHDRAWALS,
    withholding_tax: float = DEFAULT_WITHHOLDING_TAX,
    cgt_rate: float = DEFAULT_CGT_RATE,
    cgt_exemption: float = DEFAULT_CGT_EXEMPTION,
    tob_bonds: float = DEFAULT_TOB_BONDS,
    tob_dist: float = DEFAULT_TOB_DIST,
    tob_caps: Mapping[float, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run monthly tax-aware or naive portfolio simulation without mutating globals."""
    n = len(data)
    caps = TOB_CAPS if tob_caps is None else tob_caps
    rebal_set = set(rebalance_months)

    # Tax rates for this run (all zero in the gross version)
    wht = withholding_tax if taxes else 0.0
    cgt = cgt_rate if taxes else 0.0
    tob_E = (tob_acc if accumulating else tob_dist) if taxes else 0.0
    tob_B = tob_bonds if taxes else 0.0

    # Starting portfolio sleeves and average-cost bases
    E = w_equity * initial_wealth
    B = w_bonds * initial_wealth
    C = w_cash * initial_wealth
    basis = E
    basis_B = B
    initial_tob = (
        tob_tax(E, tob_E, caps) + tob_tax(B, tob_B, caps)
        if pay_initial_tob
        else 0.0
    )
    C = C - initial_tob

    ytd_gain = 0.0
    year_gain = 0.0
    n_paid = 0

    value = np.zeros(n)
    E_rec = np.zeros(n)
    B_rec = np.zeros(n)
    C_rec = np.zeros(n)
    net_ret = np.zeros(n)
    bill = np.zeros(n)
    tax_div = np.zeros(n)
    tax_int = np.zeros(n)
    tax_cgt = np.zeros(n)
    tob_paid = np.zeros(n)
    traded = np.zeros(n)
    eq_sold_for_bill = np.zeros(n)
    rebalanced = np.zeros(n, dtype=bool)

    eq_tr_arr = data["eq_tr"].to_numpy()
    eq_pr_arr = data["eq_pr"].to_numpy()
    eq_div_arr = data["eq_div"].to_numpy()
    bd_int_arr = data["bd_int"].to_numpy()
    bd_price_arr = data["bd_price"].to_numpy()
    cs_int_arr = data["cs_int"].to_numpy()
    months = data.index.month

    for t in range(n):
        month = int(months[t])
        V_prev = E + B + C

        # ---- 1. Grow each sleeve ----
        if accumulating:
            E = E * (1.0 + eq_tr_arr[t])
        else:
            dividend = E * eq_div_arr[t]
            E = E * (1.0 + eq_pr_arr[t])
            tax_div[t] = wht * max(dividend, 0.0)
            E = E + dividend - tax_div[t]
            basis = basis + dividend - tax_div[t]

        bond_interest = B * bd_int_arr[t]
        cash_interest = C * cs_int_arr[t]
        tax_int[t] = wht * (max(bond_interest, 0.0) + max(cash_interest, 0.0))
        B = (
            B * (1.0 + bd_price_arr[t])
            + bond_interest
            - wht * max(bond_interest, 0.0)
        )
        basis_B = basis_B + bond_interest - wht * max(bond_interest, 0.0)
        C = C + cash_interest - wht * max(cash_interest, 0.0)

        # ---- 2. September: pay the education bill ----
        if month == withdrawal_month and n_paid < n_withdrawals:
            bill[t] = withdrawal
            n_paid += 1
            if withdrawal > 0:
                if smart_withdrawals:
                    from_C = min(withdrawal, max(C, 0.0))
                    from_B = min(withdrawal - from_C, max(B, 0.0))
                    from_E = withdrawal - from_C - from_B
                else:
                    V = E + B + C
                    if V > 0:
                        from_E = withdrawal * E / V
                        from_B = withdrawal * B / V
                        from_C = withdrawal * C / V
                    else:
                        from_E = from_B = from_C = 0.0
                C = C - from_C
                B, basis_B, gain_B = sell_equity(B, basis_B, from_B)
                ytd_gain = ytd_gain + gain_B
                E, basis, gain = sell_equity(E, basis, from_E)
                ytd_gain = ytd_gain + gain
                eq_sold_for_bill[t] = from_E
                cost = tob_tax(from_E, tob_E, caps) + tob_tax(from_B, tob_B, caps)
                tob_paid[t] += cost
                traded[t] += from_E + from_B
                B, basis_B, C, gain_B = pay_from_cash(B, basis_B, C, cost)
                ytd_gain = ytd_gain + gain_B

        # ---- 3. Rebalance to the target weights? ----
        V = E + B + C
        if bands:
            rebalance = (V > 0) and ((E / V < band_low) or (E / V > band_high))
        else:
            rebalance = month in rebal_set

        if rebalance and V > 0:
            trade_E = w_equity * V - E
            trade_B = w_bonds * V - B
            trade_C = w_cash * V - C
            if trade_E < 0:
                E, basis, gain = sell_equity(E, basis, -trade_E)
                ytd_gain = ytd_gain + gain
            else:
                E = E + trade_E
                basis = basis + trade_E
            if trade_B < 0:
                B, basis_B, gain_B = sell_equity(B, basis_B, -trade_B)
                ytd_gain = ytd_gain + gain_B
            else:
                B = B + trade_B
                basis_B = basis_B + trade_B
            C = C + trade_C
            cost = tob_tax(abs(trade_E), tob_E, caps) + tob_tax(
                abs(trade_B), tob_B, caps
            )
            tob_paid[t] += cost
            traded[t] += abs(trade_E) + abs(trade_B)
            B, basis_B, C, gain_B = pay_from_cash(B, basis_B, C, cost)
            ytd_gain = ytd_gain + gain_B
            rebalanced[t] = True

        # ---- 3b. Optional harvest in December ----
        if harvest and month == 12 and E > basis and ytd_gain < cgt_exemption:
            gain_fraction = 1.0 - basis / E
            amount = min((cgt_exemption - ytd_gain) / gain_fraction, E)
            E, basis, gain = sell_equity(E, basis, amount)
            E = E + amount
            basis = basis + amount
            ytd_gain = ytd_gain + gain
            cost = 2.0 * tob_tax(amount, tob_E, caps)
            tob_paid[t] += cost
            traded[t] += 2.0 * amount
            B, basis_B, C, gain_B = pay_from_cash(B, basis_B, C, cost)
            ytd_gain = ytd_gain + gain_B

        # ---- 4. December: capital gains tax on the year's net gains ----
        if month == 12:
            tax_cgt[t] = cgt * max(ytd_gain - cgt_exemption, 0.0)
            B, basis_B, C, gain_B = pay_from_cash(B, basis_B, C, tax_cgt[t])
            year_gain = ytd_gain
            ytd_gain = gain_B

        # ---- 5. Record the month ----
        value[t] = E + B + C
        E_rec[t], B_rec[t], C_rec[t] = E, B, C
        net_ret[t] = (value[t] + bill[t]) / V_prev - 1.0 if V_prev > 0 else 0.0

    # ---- Liquidation on the last day ----
    final_year_gain = (
        year_gain + ytd_gain if data.index[-1].month == 12 else ytd_gain
    )
    unrealised = (E - basis) + (B - basis_B)
    liq_cgt = max(
        cgt * max(final_year_gain + unrealised - cgt_exemption, 0.0) - tax_cgt[-1],
        0.0,
    )
    liq_tob = tob_tax(E, tob_E, caps) + tob_tax(B, tob_B, caps)

    eq_weight = np.where(value > 0, E_rec / value, 0.0)
    res = pd.DataFrame(
        {
            "value": value,
            "E": E_rec,
            "B": B_rec,
            "C": C_rec,
            "eq_weight": eq_weight,
            "net_ret": net_ret,
            "withdrawal": bill,
            "tax_div": tax_div,
            "tax_int": tax_int,
            "tax_cgt": tax_cgt,
            "tob": tob_paid,
            "traded": traded,
            "rebalanced": rebalanced,
            "eq_sold_for_bill": eq_sold_for_bill,
        },
        index=data.index,
    )
    summary = {
        "initial_tob": float(initial_tob),
        "liq_cgt": float(liq_cgt),
        "liq_tob": float(liq_tob),
        "wealth_after_liquidation": float(value[-1] - liq_cgt - liq_tob),
    }
    return res, summary


# ---------------------------------------------------------------------------
# Performance metrics, cost attribution & client scorecard (Sections 5-7)
# ---------------------------------------------------------------------------
def cumulative(r: pd.Series) -> pd.Series:
    """Growth of 1 EUR starting at 1.0 in the month before the first return."""
    first = r.index[0] - pd.DateOffset(months=1)
    return pd.concat([pd.Series([1.0], index=[first]), (1.0 + r).cumprod()])


def drawdown_series(r: pd.Series) -> pd.Series:
    """Underwater drawdown series in decimal form (<= 0.0)."""
    wealth = cumulative(r)
    hwm = wealth.cummax()
    return (wealth - hwm) / hwm


def performance(
    p: pd.Series,
    s: pd.Series,
    r_f: pd.Series,
    b: pd.Series | None = None,
    infl: pd.Series | None = None,
) -> dict[str, float]:
    """Compute Section 5.3 performance measures (Beta not annualized)."""
    p_ex = p - r_f
    s_ex = s - r_f
    s_var = float(s_ex.var())
    beta = float(p_ex.cov(s_ex) / s_var) if s_var > 1e-16 else np.nan

    p_ex_std = float(p_ex.std())
    sharpe = (
        float((12.0 * p_ex.mean()) / (np.sqrt(12.0) * p_ex_std))
        if p_ex_std > 1e-12
        else np.nan
    )

    wealth = cumulative(p)
    hwm = wealth.cummax()
    dd = (hwm - wealth) / hwm

    out: dict[str, float] = {
        "Annualized return": float(12.0 * p.mean()),
        "Volatility": float(np.sqrt(12.0) * p.std()),
        "Sharpe ratio": sharpe,
        "Beta": beta,
        "Alpha (annualized)": (
            float(12.0 * (p_ex.mean() - beta * s_ex.mean()))
            if not np.isnan(beta)
            else np.nan
        ),
        "Information ratio": np.nan,
        "Max drawdown": float(dd.max()),
        "Real return (minus Belgian HICP)": (
            float(12.0 * (p.mean() - infl.mean())) if infl is not None else np.nan
        ),
    }
    if b is not None:
        tracking_error = p - b
        te_std = float(tracking_error.std())
        if te_std > 1e-12:
            out["Information ratio"] = float(
                (12.0 * tracking_error.mean()) / (np.sqrt(12.0) * te_std)
            )
    return out


def costs(res: pd.DataFrame, summary: Mapping[str, float]) -> dict[str, float]:
    """Compute taxes, TOB, turnover, rebalances, forced equity sales, and final wealth."""
    years = len(res) / 12.0
    mean_val = float(res["value"].mean())
    turnover = (
        float(res["traded"].sum() / 2.0 / mean_val / years)
        if mean_val > 0 and years > 0
        else 0.0
    )
    return {
        "Taxes paid (EUR)": float(
            res[["tax_div", "tax_int", "tax_cgt"]].sum().sum()
            + summary["liq_cgt"]
        ),
        "  dividend tax": float(res["tax_div"].sum()),
        "  interest tax": float(res["tax_int"].sum()),
        "  capital gains tax (incl. liquidation)": float(
            res["tax_cgt"].sum() + summary["liq_cgt"]
        ),
        "TOB paid (EUR, incl. purchase and liquidation)": float(
            res["tob"].sum() + summary["initial_tob"] + summary["liq_tob"]
        ),
        "Turnover (one-way, per year)": turnover,
        "Number of rebalances": int(res["rebalanced"].sum()),
        "Septembers selling equities": int((res["eq_sold_for_bill"] > 1e-6).sum()),
        "Wealth after liquidation (EUR)": float(summary["wealth_after_liquidation"]),
    }


def drag_breakdown(
    res: pd.DataFrame, summary: Mapping[str, float]
) -> dict[str, float]:
    """Non-overlapping 5-bucket breakdown of all taxes and TOB paid in EUR."""
    return {
        "Dividend WHT": float(res["tax_div"].sum()),
        "Interest WHT": float(res["tax_int"].sum()),
        "Annual CGT": float(res["tax_cgt"].sum()),
        "TOB Friction": float(res["tob"].sum() + summary["initial_tob"]),
        "Liquidation CGT + TOB": float(summary["liq_cgt"] + summary["liq_tob"]),
    }


def switch_variants_table(
    data: pd.DataFrame,
    naive_res: pd.DataFrame,
    naive_sum: Mapping[str, float],
    **mandate_kwargs: Any,
) -> pd.DataFrame:
    """Reproduce Section 6 switch-by-switch and TOB 1.32% comparison table."""
    base_kwargs = dict(mandate_kwargs)
    tob_acc_default = base_kwargs.pop("tob_acc", DEFAULT_TOB_ACC)

    variants = {
        "Naive (all switches off)": dict(tob_acc=tob_acc_default),
        "accumulating only": dict(accumulating=True, tob_acc=tob_acc_default),
        "bands only": dict(bands=True, tob_acc=tob_acc_default),
        "smart_withdrawals only": dict(
            smart_withdrawals=True, tob_acc=tob_acc_default
        ),
        "Tax-aware (all three)": dict(
            accumulating=True,
            bands=True,
            smart_withdrawals=True,
            tob_acc=tob_acc_default,
        ),
        "Tax-aware + harvest": dict(
            accumulating=True,
            bands=True,
            smart_withdrawals=True,
            harvest=True,
            tob_acc=tob_acc_default,
        ),
        "Tax-aware, accumulating ETF TOB 1.32%": dict(
            accumulating=True,
            bands=True,
            smart_withdrawals=True,
            tob_acc=0.0132,
        ),
    }

    rows: dict[str, dict[str, float]] = {}
    for name, switches in variants.items():
        run_kwargs = {**base_kwargs, **switches}
        res, summary = backtest(data, **run_kwargs)
        c = costs(res, summary)
        rows[name] = {
            "Ann. net return": float(12.0 * res["net_ret"].mean()),
            "Value added (% a year)": float(
                12.0 * (res["net_ret"] - naive_res["net_ret"]).mean()
            ),
            "Wealth after liquidation (EUR)": float(
                summary["wealth_after_liquidation"]
            ),
            "Value added (EUR)": float(
                summary["wealth_after_liquidation"]
                - naive_sum["wealth_after_liquidation"]
            ),
            "Taxes (EUR)": float(c["Taxes paid (EUR)"]),
            "TOB (EUR)": float(
                c["TOB paid (EUR, incl. purchase and liquidation)"]
            ),
            "Septembers selling equities": int(c["Septembers selling equities"]),
        }
    return pd.DataFrame(rows).T


def switch_attribution_sequential(
    data: pd.DataFrame,
    **mandate_kwargs: Any,
) -> pd.DataFrame:
    """Run backtest() sequentially to isolate incremental value added per lever."""
    steps = [
        (
            "Naive Baseline",
            dict(
                accumulating=False,
                bands=False,
                smart_withdrawals=False,
                harvest=False,
            ),
        ),
        (
            "+ Accumulating ETF",
            dict(
                accumulating=True,
                bands=False,
                smart_withdrawals=False,
                harvest=False,
            ),
        ),
        (
            "+ Tolerance Bands",
            dict(
                accumulating=True,
                bands=True,
                smart_withdrawals=False,
                harvest=False,
            ),
        ),
        (
            "+ Smart Withdrawals",
            dict(
                accumulating=True,
                bands=True,
                smart_withdrawals=True,
                harvest=False,
            ),
        ),
        (
            "+ Dec Gain Harvesting",
            dict(
                accumulating=True,
                bands=True,
                smart_withdrawals=True,
                harvest=True,
            ),
        ),
    ]

    records: list[dict[str, Any]] = []
    prev_wealth: float | None = None
    prev_ret: float | None = None
    naive_wealth: float | None = None

    for label, sw in steps:
        res, summary = backtest(data, **{**mandate_kwargs, **sw})
        wealth = float(summary["wealth_after_liquidation"])
        ann_ret = float(12.0 * res["net_ret"].mean())
        if naive_wealth is None:
            naive_wealth = wealth
        inc_eur = 0.0 if prev_wealth is None else wealth - prev_wealth
        inc_ret = 0.0 if prev_ret is None else ann_ret - prev_ret
        records.append(
            {
                "step": label,
                "wealth_after_liquidation": wealth,
                "incremental_eur": inc_eur,
                "cumulative_eur": wealth - naive_wealth,
                "ann_return": ann_ret,
                "incremental_return": inc_ret,
            }
        )
        prev_wealth = wealth
        prev_ret = ann_ret

    return pd.DataFrame(records)


def tob_sensitivity_table(
    data: pd.DataFrame,
    naive_res: pd.DataFrame,
    naive_sum: Mapping[str, float],
    *,
    accumulating: bool = True,
    bands: bool = True,
    smart_withdrawals: bool = True,
    harvest: bool = False,
    **mandate_kwargs: Any,
) -> pd.DataFrame:
    """Compare portfolio outcomes across Belgian TOB rate regimes (0.12%, 0.35%, 1.32%)."""
    regimes = [
        (0.0012, "EEA Non-Belgian UCITS", "€1,300"),
        (0.0035, "Non-EEA ETF", "€1,600"),
        (0.0132, "Belgian FSMA-Registered Acc. ETF", "€4,000"),
    ]
    base_kwargs = dict(mandate_kwargs)
    base_kwargs.pop("tob_acc", None)

    records: list[dict[str, Any]] = []
    for rate, label, cap_label in regimes:
        res, summary = backtest(
            data,
            accumulating=accumulating,
            bands=bands,
            smart_withdrawals=smart_withdrawals,
            harvest=harvest,
            tob_acc=rate,
            **base_kwargs,
        )
        c = costs(res, summary)
        wealth = float(summary["wealth_after_liquidation"])
        extra = wealth - float(naive_sum["wealth_after_liquidation"])
        ann_va = float(12.0 * (res["net_ret"] - naive_res["net_ret"]).mean())
        records.append(
            {
                "rate": rate,
                "rate_label": f"{rate * 100:.2f}%",
                "regime": label,
                "cap": cap_label,
                "tob_paid": float(
                    c["TOB paid (EUR, incl. purchase and liquidation)"]
                ),
                "taxes_paid": float(c["Taxes paid (EUR)"]),
                "ann_value_added": ann_va,
                "wealth_after_liquidation": wealth,
                "value_added_eur": extra,
            }
        )
    return pd.DataFrame(records)


def build_scorecard(
    perf_taxaware: Mapping[str, float],
    costs_taxaware: Mapping[str, float],
    extra_wealth: float,
    n_withdrawals: int = DEFAULT_N_WITHDRAWALS,
) -> list[dict[str, Any]]:
    """Build the 5-row Lambert Family client objectives scorecard (Section 7)."""
    real_ret = float(perf_taxaware["Real return (minus Belgian HICP)"])
    vol = float(perf_taxaware["Volatility"])
    mdd = float(perf_taxaware["Max drawdown"])
    forced_sales = int(costs_taxaware["Septembers selling equities"])

    return [
        {
            "objective": "Beat inflation (Real return vs. Belgian HICP)",
            "target": "> 0.00% / yr",
            "measured": f"{real_ret:+.2%} / yr",
            "passed": real_ret > 0.0,
        },
        {
            "objective": "Low volatility (Annualized portfolio volatility)",
            "target": "5.00% – 8.00%",
            "measured": f"{vol:.2%}",
            "passed": 0.05 <= vol <= 0.08,
        },
        {
            "objective": "Limited losses (Maximum drawdown ceiling)",
            "target": "< 15.00% (-15% limit)",
            "measured": f"-{mdd:.2%}",
            "passed": mdd < 0.15,
        },
        {
            "objective": "Never sell equities to pay an education bill",
            "target": f"0 / {n_withdrawals} yrs",
            "measured": f"{forced_sales} / {n_withdrawals} yrs",
            "passed": forced_sales == 0,
        },
        {
            "objective": "Add value after taxes & liquidation vs. Naive",
            "target": "> €0",
            "measured": (
                f"+€{extra_wealth:,.0f}"
                if extra_wealth >= 0
                else f"-€{abs(extra_wealth):,.0f}"
            ),
            "passed": extra_wealth > 0.0,
        },
    ]
