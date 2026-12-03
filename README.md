# Lambert Family Mandate — Belgian Tax-Aware Portfolio Simulator

**2270 Financial Modeling · MSc Finance · Group BX**

Group Members:
- Alexis Moreno
- Benjamin Di Prima
- Luka Semedo Glod
- Matin Hemmati
- Marguerite de La Roche
- Rodrigo Antonio dos Santos Ferro

**Live App:** `https://finmod2270-bx-lambert-backtest-app-yjddtxhx3mjlccqemk3t9x.streamlit.app/`

---

## Overview

This Streamlit web application models and compares a **Naive** quarterly-rebalanced portfolio against a **Tax-Aware** portfolio for the Lambert family's €1.20M mandate under the **Belgian 2026 tax regime**, backtested over 240 months (**January 2006 – December 2025**) using live Yahoo Finance and FRED market data.

Key capabilities:
- **Interactive Allocation & Drift Controls:** Adjust equity/bond weights (keeping 10% cash liquidity) and rebalancing tolerance bands, or trigger one-click scenario presets (`Prospectus Baseline`, `Growth Tilt (50/40/10)`, `Belgian ETF (1.32% TOB)`, `Max Tax Opt (+Harvest)`).
- **Four Tax-Aware Levers:** Toggle Accumulating UCITS ETF (avoiding 30% dividend WHT), Tolerance-Band Rebalancing, Smart Withdrawal Order (cash → bonds → equities for €40k/yr September education bills), and December €20k Gain Harvesting.
- **Tax Regime Sensitivity:** Explore Belgian TOB tiers (`0.12%`, `0.35%`, `1.32%`), Capital Gains Tax rate, annual couple exemption, and September bill size.
- **Zero Static Data Files:** Market data is downloaded live via `yfinance` and FRED (`fredapi` with automatic fallback to FRED's public CSV endpoint) and cached for 24 hours.

---

## Repository Structure

```text
.
├── .streamlit/
│   └── config.toml      # Light private-wealth theme & Streamlit settings
├── .gitignore
├── README.md
├── app.py               # Streamlit dashboard UI, Plotly charts & custom CSS
├── engine.py            # Standalone financial engine, API loader & metrics
├── requirements.txt     # Python dependencies
└── verify_parity.py     # CLI parity & smoke test suite against Lambert_backtest.ipynb
```

---

## Local Setup & Execution

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python verify_parity.py
streamlit run app.py
```

---

## Streamlit Community Cloud Deployment & `FRED_API_KEY`

1. Push this repository to GitHub (`engine.py`, `app.py`, `verify_parity.py`, `requirements.txt`, `README.md`, `.gitignore`, `.streamlit/config.toml`).
2. Deploy via [share.streamlit.io](https://share.streamlit.io) pointing to `app.py`.
3. *(Optional)* In Streamlit Cloud **App Settings → Secrets**, add:
   ```toml
   FRED_API_KEY = "your_fred_api_key_here"
   ```
   If `FRED_API_KEY` is omitted (locally or on Streamlit Cloud), `engine.py` automatically falls back to FRED's public CSV endpoint (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=...`) with identical series values.

---

## Verification & Generative-AI Disclosure

All financial formulas, `.shift(1)` no-look-ahead return alignments, average-cost tax basis accounting, TOB caps, and Section 5–7 metrics are verified directly against `Lambert_backtest.ipynb` via `verify_parity.py` (including the Section 4.1 3-month hand-calculated check, Section 4.2 plausibility assertions, and baseline parity checks). Generative AI tools were used to structure the modular Python engine, Streamlit layout, and Plotly visualizations, with all numerical outputs independently cross-checked against the reference notebook.

*Academic simulation only — not financial or tax advice.*
