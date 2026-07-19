# Remittance-Linked Microcredit — Synthetic Data Demo

A sample dataset + Streamlit dashboard for prototyping a microcredit model where
UAE-based investors fund microloans to Philippine households with regular OFW
remittance income.

**All data is synthetic** — generated with `generate_data.py`, seeded for
reproducibility. No real people, transactions, or amounts.

## Files

| File | What it is |
|---|---|
| `generate_data.py` | Generates all 5 CSVs into `data/` |
| `app.py` | Streamlit dashboard reading from `data/` |
| `data/borrowers.csv` | 500 Philippine borrowers, linked to a UAE-based remittance sender each |
| `data/remittances.csv` | ~7,000 remittance transactions (with Dec seasonal spike) |
| `data/loans.csv` | ~450 loans, sized relative to remittance capacity, with realistic default patterns |
| `data/repayments.csv` | Installment-level repayment history per loan |
| `data/investors.csv` | 80 UAE-based investors funding the loan pool (Fixed Note / Profit Share products) |
| `requirements.txt` | Python dependencies |

## How the synthetic risk model works (so the data isn't just random noise)

- Each borrower has a **remittance consistency score** (0–1). Loan default
  probability is inversely related to this score — less consistent
  remittance history → higher default risk.
- Each borrower's remittance sender is tagged with a **UAE employer sector**
  (Hospitality, Healthcare, Construction, etc.), each carrying a different
  risk multiplier — this drives the sector-concentration chart.
- Loan size is capped as a multiple of the borrower's average monthly
  remittance, tighter for less consistent senders — mirrors the
  remittance-based underwriting logic discussed.
- Remittance amounts include a December seasonal spike, matching real OFW
  sending patterns.

Regenerate anytime with a different sample size or seed by editing the
constants at the top of `generate_data.py`.

## Run locally

```bash
pip install -r requirements.txt
python3 generate_data.py   # only needed once, or to refresh the sample
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Deploy to Streamlit Community Cloud (free)

1. Push this folder to a GitHub repo (include the `data/` folder, or run
   `generate_data.py` as a first step in the app so it's generated fresh
   on deploy).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, click **New app**.
3. Point it at your repo, branch, and `app.py` as the main file.
4. Deploy — it installs `requirements.txt` automatically.

## Extending this

- Swap in real anonymized/aggregated data once you have a pilot partner
  (e.g. a licensed MFI) — the schema is designed to map cleanly onto real
  loan and remittance records.
- Add an investor-return simulator tab (spread math from gross APR →
  net investor yield after defaults, opex, and FX).
- Add a cohort view: track a single sender's remittance pattern against
  their linked borrower's repayment behavior over time.
