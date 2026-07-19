"""
Synthetic data generator for a remittance-linked microcredit model:
UAE-based (Dubai) Filipino investors funding microloans to Philippine
households that receive regular OFW remittances from the UAE.

All data is fabricated for demo/prototyping purposes only.
Run: python3 generate_data.py
Outputs CSVs into ./data/
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

SEED = 42
rng = np.random.default_rng(SEED)
OUT_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT_DIR, exist_ok=True)

TODAY = datetime(2026, 7, 19)

# ---------------------------------------------------------------------------
# Reference lists
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Maria", "Jose", "Juan", "Ana", "Rosa", "Pedro", "Carmen", "Antonio",
    "Elena", "Ramon", "Grace", "Angelo", "Marites", "Ferdinand", "Luzviminda",
    "Roberto", "Josephine", "Danilo", "Cristina", "Eduardo", "Precious",
    "Jomar", "Aiza", "Reynaldo", "Charmaine", "Noel", "Vilma", "Arnel",
    "Melody", "Renato",
]
LAST_NAMES = [
    "Santos", "Reyes", "Cruz", "Bautista", "Ocampo", "Garcia", "Torres",
    "Flores", "Ramos", "Villanueva", "Mendoza", "Castillo", "Aquino",
    "Del Rosario", "Gonzales", "Pascual", "Navarro", "Domingo", "Rivera",
    "Salazar",
]

PH_REGIONS = [
    "Western Visayas", "Central Visayas", "Ilocos Region", "Bicol Region",
    "Central Luzon", "CALABARZON", "Davao Region", "Northern Mindanao",
    "Eastern Visayas", "Cagayan Valley",
]

UAE_CITIES = ["Dubai", "Abu Dhabi", "Sharjah"]

SENDER_SECTORS = [
    "Hospitality", "Healthcare", "Construction", "Domestic Work",
    "Retail", "Customer Service", "Aviation", "Marketing/Admin",
]

# sector-level base risk multiplier (portfolio concentration story)
SECTOR_RISK = {
    "Hospitality": 1.15, "Healthcare": 0.75, "Construction": 1.35,
    "Domestic Work": 1.10, "Retail": 1.05, "Customer Service": 0.95,
    "Aviation": 1.20, "Marketing/Admin": 0.90,
}

CHANNELS = ["Al Ansari Exchange", "Western Union", "LBC Express",
            "Cebuana Lhuillier", "GCash Transfer", "Bank Wire"]

RELATIONSHIP = ["Spouse", "Parent", "Child", "Sibling"]

LOAN_PURPOSE = ["Education", "Medical", "Small Business", "Emergency",
                "Home Improvement", "Debt Consolidation"]


def rand_name():
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


# ---------------------------------------------------------------------------
# 1. Borrowers (Philippines) — each linked to a UAE remittance sender
# ---------------------------------------------------------------------------
N_BORROWERS = 500

borrower_ids = [f"BOR-{i:04d}" for i in range(1, N_BORROWERS + 1)]
regions = rng.choice(PH_REGIONS, N_BORROWERS)
sectors = rng.choice(SENDER_SECTORS, N_BORROWERS)
relationships = rng.choice(RELATIONSHIP, N_BORROWERS, p=[0.35, 0.30, 0.10, 0.25])
household_size = rng.integers(2, 7, N_BORROWERS)
months_history = rng.integers(4, 60, N_BORROWERS)

# remittance consistency: 0-1, beta distribution skewed toward reliable senders
consistency = rng.beta(5, 2, N_BORROWERS).round(3)

# average monthly remittance in PHP, correlated loosely with sector
base_remit = rng.normal(18000, 6000, N_BORROWERS)
sector_adj = np.array([1.3 if s == "Healthcare" else 1.15 if s == "Aviation"
                        else 0.9 if s == "Domestic Work" else 1.0
                        for s in sectors])
monthly_remittance_php = np.clip(base_remit * sector_adj, 4000, 60000).round(0)

channel_pref = rng.choice(CHANNELS, N_BORROWERS,
                           p=[0.28, 0.20, 0.15, 0.17, 0.15, 0.05])

borrowers = pd.DataFrame({
    "borrower_id": borrower_ids,
    "name": [rand_name() for _ in range(N_BORROWERS)],
    "region": regions,
    "household_size": household_size,
    "sender_relationship": relationships,
    "sender_employer_sector": sectors,
    "primary_remittance_channel": channel_pref,
    "months_remittance_history": months_history,
    "remittance_consistency_score": consistency,
    "avg_monthly_remittance_php": monthly_remittance_php,
})

# ---------------------------------------------------------------------------
# 2. Remittance transactions (last N months per borrower)
# ---------------------------------------------------------------------------
remit_rows = []
txn_id = 1
for _, b in borrowers.iterrows():
    n_months = min(int(b["months_remittance_history"]), 18)  # cap history shown
    for m in range(n_months):
        txn_date = TODAY - timedelta(days=30 * m + int(rng.integers(0, 5)))
        # consistency score drives probability transfer happened & variance
        happened = rng.random() < (0.5 + 0.5 * b["remittance_consistency_score"])
        if not happened:
            continue
        variance = rng.normal(1.0, 0.35 * (1 - b["remittance_consistency_score"]) + 0.05)
        amount = max(1000, b["avg_monthly_remittance_php"] * variance)
        # December seasonal bump
        if txn_date.month == 12:
            amount *= rng.uniform(1.2, 1.6)
        remit_rows.append({
            "transaction_id": f"RMT-{txn_id:06d}",
            "borrower_id": b["borrower_id"],
            "date": txn_date.date().isoformat(),
            "amount_php": round(amount, 2),
            "channel": rng.choice(CHANNELS, p=[0.28, 0.20, 0.15, 0.17, 0.15, 0.05]),
        })
        txn_id += 1

remittances = pd.DataFrame(remit_rows)

# ---------------------------------------------------------------------------
# 3. Loans — sized relative to remittance capacity
# ---------------------------------------------------------------------------
loan_rows = []
loan_id = 1
for _, b in borrowers.iterrows():
    n_loans = rng.choice([0, 1, 1, 2], p=[0.15, 0.55, 0.20, 0.10])
    for _ in range(n_loans):
        term = int(rng.choice([3, 6, 9, 12]))
        # loan sized as a multiple of monthly remittance, tighter for less consistent senders
        max_multiple = 1.5 + 2.5 * b["remittance_consistency_score"]
        principal = round(b["avg_monthly_remittance_php"] * rng.uniform(0.5, max_multiple) / 500) * 500
        principal = min(max(principal, 3000), 60000)
        apr = round(rng.uniform(24, 38), 1)
        disb_days_ago = int(rng.integers(15, 540))
        disb_date = TODAY - timedelta(days=disb_days_ago)

        # default probability driven by consistency score + sector risk, not a flat KPI
        sector_mult = SECTOR_RISK[b["sender_employer_sector"]]
        base_default_prob = 0.09
        default_prob = np.clip(
            base_default_prob * sector_mult * (1.6 - b["remittance_consistency_score"]),
            0.01, 0.45
        )
        months_elapsed = disb_days_ago / 30
        if months_elapsed >= term:
            roll = rng.random()
            status = "Defaulted" if roll < default_prob else "Completed"
        else:
            roll = rng.random()
            status = "Defaulted" if roll < default_prob * (months_elapsed / max(term, 1)) else \
                      ("Late" if rng.random() < 0.12 else "Active")

        loan_rows.append({
            "loan_id": f"LN-{loan_id:05d}",
            "borrower_id": b["borrower_id"],
            "principal_php": principal,
            "apr_pct": apr,
            "term_months": term,
            "purpose": rng.choice(LOAN_PURPOSE),
            "disbursement_date": disb_date.date().isoformat(),
            "status": status,
        })
        loan_id += 1

loans = pd.DataFrame(loan_rows)

# ---------------------------------------------------------------------------
# 4. Repayment schedule / history (derived from loans)
# ---------------------------------------------------------------------------
repay_rows = []
repay_id = 1
for _, l in loans.iterrows():
    monthly_principal = l["principal_php"] / l["term_months"]
    monthly_interest = l["principal_php"] * (l["apr_pct"] / 100 / 12)
    installment = round(monthly_principal + monthly_interest, 2)
    disb = datetime.fromisoformat(l["disbursement_date"])
    for m in range(1, l["term_months"] + 1):
        due_date = disb + timedelta(days=30 * m)
        if due_date > TODAY:
            break
        if l["status"] == "Defaulted" and m > int(l["term_months"] * rng.uniform(0.3, 0.8)):
            paid = 0.0
            days_late = int(rng.integers(30, 120))
            pay_date = None
        else:
            on_time = rng.random() < 0.82
            days_late = 0 if on_time else int(rng.integers(1, 25))
            paid = installment
            pay_date = (due_date + timedelta(days=days_late)).date().isoformat()
        repay_rows.append({
            "repayment_id": f"RPY-{repay_id:06d}",
            "loan_id": l["loan_id"],
            "installment_number": m,
            "due_date": due_date.date().isoformat(),
            "amount_due_php": installment,
            "amount_paid_php": paid,
            "payment_date": pay_date,
            "days_late": days_late,
        })
        repay_id += 1

repayments = pd.DataFrame(repay_rows)

# ---------------------------------------------------------------------------
# 5. Investors (UAE-based, funding capital into the loan pool)
# ---------------------------------------------------------------------------
N_INVESTORS = 80
FIRST_NAMES_INV = FIRST_NAMES + ["Ahmed", "Fatima", "Rashid", "Layla", "Omar", "Noura"]
LAST_NAMES_INV = LAST_NAMES + ["Al Mansoori", "Al Falasi", "Khan", "Hussain"]

product_type = rng.choice(["Fixed Note", "Profit Share"], N_INVESTORS, p=[0.65, 0.35])
tenor = rng.choice([6, 12, 18, 24], N_INVESTORS, p=[0.15, 0.45, 0.25, 0.15])
capital_aed = np.round(rng.lognormal(mean=9.7, sigma=0.7, size=N_INVESTORS) / 100) * 100
capital_aed = np.clip(capital_aed, 5000, 500000)

quoted_rate = np.where(
    product_type == "Fixed Note",
    rng.uniform(8, 11, N_INVESTORS),
    rng.uniform(10, 16, N_INVESTORS),
).round(2)

invest_date = [TODAY - timedelta(days=int(rng.integers(30, 720))) for _ in range(N_INVESTORS)]

investors = pd.DataFrame({
    "investor_id": [f"INV-{i:03d}" for i in range(1, N_INVESTORS + 1)],
    "name": [f"{rng.choice(FIRST_NAMES_INV)} {rng.choice(LAST_NAMES_INV)}" for _ in range(N_INVESTORS)],
    "city": rng.choice(UAE_CITIES, N_INVESTORS, p=[0.65, 0.20, 0.15]),
    "capital_aed": capital_aed,
    "product_type": product_type,
    "tenor_months": tenor,
    "quoted_annual_rate_pct": quoted_rate,
    "investment_date": [d.date().isoformat() for d in invest_date],
})

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
borrowers.to_csv(os.path.join(OUT_DIR, "borrowers.csv"), index=False)
remittances.to_csv(os.path.join(OUT_DIR, "remittances.csv"), index=False)
loans.to_csv(os.path.join(OUT_DIR, "loans.csv"), index=False)
repayments.to_csv(os.path.join(OUT_DIR, "repayments.csv"), index=False)
investors.to_csv(os.path.join(OUT_DIR, "investors.csv"), index=False)

print("Generated:")
for name, df in [("borrowers", borrowers), ("remittances", remittances),
                  ("loans", loans), ("repayments", repayments),
                  ("investors", investors)]:
    print(f"  {name}.csv -> {len(df)} rows")
