"""CLI parity verification script against Lambert_backtest.ipynb (Sections 4-7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

import engine


def run_hand_calculated_test() -> None:
    """Section 4.1: Hand-calculated 3-month constant-return check."""
    test_dates = pd.to_datetime(["2006-07-01", "2006-08-01", "2006-09-01"])
    test_data = pd.DataFrame(
        {
            "eq_tr": 0.02,
            "eq_pr": 0.015,
            "eq_div": 0.005,
            "bd_int": 0.0025,
            "bd_price": 0.0,
            "cs_int": 0.002,
            "rf": 0.002,
            "infl": 0.0,
        },
        index=test_dates,
    )
    test_res, _ = engine.backtest(test_data, pay_initial_tob=False)

    E, B, C, basis = 420_000.0, 660_000.0, 120_000.0, 420_000.0
    V_aug = 0.0
    for month in [7, 8, 9]:
        dividend = E * 0.005
        E = E * 1.015 + dividend * 0.7
        basis = basis + dividend * 0.7
        B = B * (1.0 + 0.0025 * 0.7)
        C = C * (1.0 + 0.002 * 0.7)
        if month == 8:
            V_aug = E + B + C

    V = E + B + C
    sell_E, sell_B, sell_C = 40_000 * E / V, 40_000 * B / V, 40_000 * C / V
    gain_1 = sell_E * (1.0 - basis / E)
    basis = basis - sell_E * basis / E
    E, B, C = E - sell_E, B - sell_B, C - sell_C
    tob_1 = 0.0012 * (sell_E + sell_B)
    C = C - tob_1
    V = E + B + C
    trade_E, trade_B = 0.35 * V - E, 0.55 * V - B
    gain_2 = -trade_E * (1.0 - basis / E) if trade_E < 0 else 0.0
    tob_2 = 0.0012 * (abs(trade_E) + abs(trade_B))
    V_sep = V - tob_2
    ret_sep = (V_sep + 40_000.0) / V_aug - 1.0

    print("=== Section 4.1: Hand-Calculated Three-Month Test ===")
    print(f"September value:  engine {test_res['value'].iloc[-1]:,.2f} | by hand {V_sep:,.2f}")
    print(f"September return: engine {test_res['net_ret'].iloc[-1]:.6%} | by hand {ret_sep:.6%}")
    print(f"September TOB:    engine {test_res['tob'].iloc[-1]:,.2f} | by hand {tob_1 + tob_2:,.2f}")
    print(f"Realised gains in September: {gain_1 + gain_2:,.2f}")

    assert np.isclose(test_res["value"].iloc[-1], V_sep, atol=0.01)
    assert np.isclose(test_res["net_ret"].iloc[-1], ret_sep, atol=1e-10)
    assert np.isclose(test_res["tob"].iloc[-1], tob_1 + tob_2, atol=0.01)
    assert np.isclose(test_res["eq_weight"].iloc[-1], 0.35 * V / V_sep, atol=1e-9)
    print("PASS  Hand-calculated test passed.\n")


def run_live_parity_checks() -> pd.DataFrame:
    """Section 2 & Sections 4.2-7 live API parity checks."""
    print("=== Section 2: Live Market Data Loader (Yahoo Finance + FRED CSV fallback) ===")
    data, raw, meta = engine.load_market_data(fred_api_key=None)
    print(f"Raw shape: {raw.shape} | Expected: (241, 8)")
    print(f"Returns shape: {data.shape} | Expected: (240, 8)")
    print(f"Date range: {meta['start_date']} to {meta['end_date']} | Source: {meta['fred_source']}")
    print(f"Equity dividend yield: {12 * data['eq_div'].mean():.2%}/yr | Equity vol: {np.sqrt(12) * data['eq_tr'].std():.2%}/yr")
    assert raw.shape == (241, 8), f"Unexpected raw shape: {raw.shape}"
    assert data.shape == (240, 8), f"Unexpected data shape: {data.shape}"
    assert int(data.isna().sum().sum()) == 0

    naive, naive_sum = engine.backtest(data)
    taxaware, taxaware_sum = engine.backtest(
        data, accumulating=True, bands=True, smart_withdrawals=True
    )
    gross, gross_sum = engine.backtest(
        data, accumulating=True, bands=True, smart_withdrawals=True, taxes=False
    )

    all_off, _ = engine.backtest(
        data, accumulating=False, bands=False, smart_withdrawals=False, harvest=False
    )
    no_tax_dist, _ = engine.backtest(data, taxes=False)
    no_tax_acc, _ = engine.backtest(data, accumulating=True, taxes=False)

    print("\n=== Section 4.2: Plausibility Checks ===")
    checks = {
        "total withdrawn = EUR 560,000 in both versions": (
            naive["withdrawal"].sum() == 560_000
            and taxaware["withdrawal"].sum() == 560_000
        ),
        "taxes and TOB are never negative": all(
            (res[col] >= 0).all()
            for res in [naive, taxaware]
            for col in ["tax_div", "tax_int", "tax_cgt", "tob"]
        ),
        "the gross version pays no taxes and no TOB": (
            gross[["tax_div", "tax_int", "tax_cgt", "tob"]].sum().sum() == 0
        ),
        "all switches off reproduces the naive version exactly": all_off["value"].equals(
            naive["value"]
        ),
        "without taxes, accumulating vs distributing makes no difference": np.allclose(
            no_tax_dist["value"], no_tax_acc["value"]
        ),
        "no sleeve is ever negative": all(
            (res[["E", "B", "C"]] >= -1e-6).all().all() for res in [naive, taxaware]
        ),
    }
    for name, passed in checks.items():
        print(("PASS  " if passed else "FAIL  ") + name)
        assert passed, f"Plausibility check failed: {name}"

    value_added = 12 * (taxaware["net_ret"] - naive["net_ret"]).mean()
    vol_ta = np.sqrt(12) * taxaware["net_ret"].std()
    print(f"\nValue added: {value_added:.2%} / yr")
    print(f"Tax-aware volatility: {vol_ta:.2%}")

    print("\n=== Section 5.3: Performance Table ===")
    rf, mkt, infl = data["rf"], data["eq_tr"], data["infl"]
    perf_table = pd.DataFrame(
        {
            "Tax-aware (net)": engine.performance(
                taxaware["net_ret"], mkt, rf, b=naive["net_ret"], infl=infl
            ),
            "Naive (net)": engine.performance(naive["net_ret"], mkt, rf, infl=infl),
            "Tax-aware (gross)": engine.performance(gross["net_ret"], mkt, rf, infl=infl),
            "World equities (EUR)": engine.performance(mkt, mkt, rf, infl=infl),
        }
    )
    print(perf_table.round(4).to_string())

    print("\n=== Section 5.3: Costs Table ===")
    cost_table = pd.DataFrame(
        {
            "Tax-aware (net)": engine.costs(taxaware, taxaware_sum),
            "Naive (net)": engine.costs(naive, naive_sum),
        }
    )
    print(cost_table.round(2).to_string())

    print("\n=== Section 6: Value Added, Switch by Switch ===")
    va_table = engine.switch_variants_table(data, naive, naive_sum)
    print(va_table.round(4).to_string())

    attr_seq = engine.switch_attribution_sequential(data)
    assert len(attr_seq) == 5
    nv_drag = engine.drag_breakdown(naive, naive_sum)
    ta_drag = engine.drag_breakdown(taxaware, taxaware_sum)
    assert abs(sum(nv_drag.values()) - (engine.costs(naive, naive_sum)["Taxes paid (EUR)"] + engine.costs(naive, naive_sum)["TOB paid (EUR, incl. purchase and liquidation)"])) < 0.05
    assert abs(sum(ta_drag.values()) - (engine.costs(taxaware, taxaware_sum)["Taxes paid (EUR)"] + engine.costs(taxaware, taxaware_sum)["TOB paid (EUR, incl. purchase and liquidation)"])) < 0.05
    sens_df = engine.tob_sensitivity_table(data, naive, naive_sum)
    assert len(sens_df) == 3

    print("\n=== Section 7: Client Objectives Scorecard ===")
    ta_costs = engine.costs(taxaware, taxaware_sum)
    extra_wealth = (
        taxaware_sum["wealth_after_liquidation"] - naive_sum["wealth_after_liquidation"]
    )
    sc = pd.DataFrame(
        engine.build_scorecard(perf_table["Tax-aware (net)"], ta_costs, extra_wealth)
    )
    print(sc.to_string(index=False))

    # Assert tight parity with Lambert_backtest.ipynb reference outputs
    assert abs(value_added - 0.0026) < 0.0005, f"Unexpected value added: {value_added:.4%}"
    assert abs(vol_ta - 0.0510) < 0.001, f"Unexpected vol: {vol_ta:.4%}"
    assert ta_costs["Septembers selling equities"] == 0
    assert engine.costs(naive, naive_sum)["Septembers selling equities"] == 14
    assert abs(taxaware_sum["wealth_after_liquidation"] - 1_658_647.08) < 250.0
    assert abs(naive_sum["wealth_after_liquidation"] - 1_580_824.72) < 250.0
    print("\nPASS  All Section 5-7 baseline assertions passed.")
    return data


def run_edge_and_preset_smoke_tests(data: pd.DataFrame) -> None:
    """Verify presets and boundary parameter combinations run cleanly."""
    print("\n=== Preset & Edge-Case Smoke Tests ===")
    scenarios = [
        ("Growth Tilt (50/40/10)", dict(w_equity=0.50, w_bonds=0.40, w_cash=0.10, band_low=0.45, band_high=0.55, accumulating=True, bands=True, smart_withdrawals=True)),
        ("Belgian ETF (1.32% TOB)", dict(accumulating=True, bands=True, smart_withdrawals=True, tob_acc=0.0132)),
        ("Max Tax Opt (+Harvest)", dict(accumulating=True, bands=True, smart_withdrawals=True, harvest=True)),
        ("All Switches OFF", dict(accumulating=False, bands=False, smart_withdrawals=False, harvest=False)),
        ("Zero Tuition (bill=0)", dict(accumulating=True, bands=True, smart_withdrawals=True, withdrawal=0.0)),
        ("High Tuition (bill=80k)", dict(accumulating=True, bands=True, smart_withdrawals=True, withdrawal=80_000.0)),
        ("Zero CGT & Zero Exemption", dict(accumulating=True, bands=True, smart_withdrawals=True, cgt_rate=0.0, cgt_exemption=0.0)),
    ]
    for label, kw in scenarios:
        res, sm = engine.backtest(data, **kw)
        assert not res.isna().any().any(), f"NaNs in {label}"
        assert np.isfinite(sm["wealth_after_liquidation"]), f"Non-finite wealth in {label}"
        p = engine.performance(res["net_ret"], data["eq_tr"], data["rf"], infl=data["infl"])
        assert np.isfinite(p["Volatility"]) and np.isfinite(p["Max drawdown"])
        print(
            f"PASS  {label:<28} | Wealth: €{sm['wealth_after_liquidation']:>10,.0f} | Vol: {p['Volatility']:.2%} | MDD: -{p['Max drawdown']:.2%}"
        )


if __name__ == "__main__":
    run_hand_calculated_test()
    market_data = run_live_parity_checks()
    run_edge_and_preset_smoke_tests(market_data)
