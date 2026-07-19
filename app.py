import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Remittance-Linked Microcredit — Demo", layout="wide")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


@st.cache_data
def load_data():
    borrowers = pd.read_csv(os.path.join(DATA_DIR, "borrowers.csv"))
    remittances = pd.read_csv(os.path.join(DATA_DIR, "remittances.csv"), parse_dates=["date"])
    loans = pd.read_csv(os.path.join(DATA_DIR, "loans.csv"), parse_dates=["disbursement_date"])
    repayments = pd.read_csv(os.path.join(DATA_DIR, "repayments.csv"),
                              parse_dates=["due_date", "payment_date"])
    investors = pd.read_csv(os.path.join(DATA_DIR, "investors.csv"), parse_dates=["investment_date"])
    return borrowers, remittances, loans, repayments, investors


borrowers, remittances, loans, repayments, investors = load_data()

st.title("🇵🇭 → 🇦🇪 Remittance-Linked Microcredit — Sample Data Explorer")
st.caption(
    "All data on this page is **synthetic** — generated to prototype a model where UAE-based "
    "investors fund microloans to Philippine households with regular OFW remittance income. "
    "Not real borrowers, investors, or transactions."
)

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")
region_filter = st.sidebar.multiselect("Borrower region", sorted(borrowers["region"].unique()))
sector_filter = st.sidebar.multiselect("Sender employer sector", sorted(borrowers["sender_employer_sector"].unique()))
status_filter = st.sidebar.multiselect("Loan status", sorted(loans["status"].unique()))

b = borrowers.copy()
if region_filter:
    b = b[b["region"].isin(region_filter)]
if sector_filter:
    b = b[b["sender_employer_sector"].isin(sector_filter)]

l = loans[loans["borrower_id"].isin(b["borrower_id"])].copy()
if status_filter:
    l = l[l["status"].isin(status_filter)]

r = remittances[remittances["borrower_id"].isin(b["borrower_id"])].copy()

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
total_portfolio = l["principal_php"].sum()
active_loans = (l["status"] == "Active").sum()
default_rate = (l["status"] == "Defaulted").mean() * 100 if len(l) else 0
avg_consistency = b["remittance_consistency_score"].mean() if len(b) else 0
total_investor_capital = investors["capital_aed"].sum()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total loan portfolio (PHP)", f"₱{total_portfolio:,.0f}")
k2.metric("Active loans", f"{active_loans:,}")
k3.metric("Default rate", f"{default_rate:.1f}%")
k4.metric("Avg. remittance consistency", f"{avg_consistency:.2f} / 1.0")
k5.metric("Total investor capital (AED)", f"AED {total_investor_capital:,.0f}")

st.divider()

# ---------------------------------------------------------------------------
# Row: consistency vs default risk (the core thesis of the model)
# ---------------------------------------------------------------------------
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("Does remittance consistency predict default?")
    merged = loans.merge(borrowers, on="borrower_id")
    merged["defaulted"] = (merged["status"] == "Defaulted").astype(int)
    bins = pd.cut(merged["remittance_consistency_score"], bins=[0, 0.3, 0.5, 0.7, 0.85, 1.0])
    grp = merged.groupby(bins, observed=True)["defaulted"].mean().reset_index()
    grp["remittance_consistency_score"] = grp["remittance_consistency_score"].astype(str)
    fig = px.bar(
        grp, x="remittance_consistency_score", y="defaulted",
        labels={"remittance_consistency_score": "Remittance consistency bucket",
                "defaulted": "Default rate"},
        text_auto=".1%",
    )
    fig.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Lower remittance consistency → higher observed default rate, by design in this synthetic model.")

with col2:
    st.subheader("Sender sector concentration")
    sector_counts = borrowers["sender_employer_sector"].value_counts().reset_index()
    sector_counts.columns = ["sector", "borrowers"]
    fig2 = px.pie(sector_counts, names="sector", values="borrowers", hole=0.4)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Portfolio-level exposure if one sending sector (e.g. hospitality) sees a shock.")

st.divider()

# ---------------------------------------------------------------------------
# Row: geography + loan purpose
# ---------------------------------------------------------------------------
col3, col4 = st.columns(2)

with col3:
    st.subheader("Borrowers by Philippine region")
    reg_counts = b["region"].value_counts().reset_index()
    reg_counts.columns = ["region", "borrowers"]
    fig3 = px.bar(reg_counts.sort_values("borrowers"), x="borrowers", y="region", orientation="h")
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("Loan purpose breakdown")
    purpose_counts = l["purpose"].value_counts().reset_index()
    purpose_counts.columns = ["purpose", "loans"]
    fig4 = px.bar(purpose_counts.sort_values("loans"), x="loans", y="purpose", orientation="h")
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Row: remittance volume trend + channel mix
# ---------------------------------------------------------------------------
col5, col6 = st.columns([3, 2])

with col5:
    st.subheader("Monthly remittance volume (PHP)")
    monthly = r.copy()
    monthly["month"] = monthly["date"].dt.to_period("M").dt.to_timestamp()
    trend = monthly.groupby("month")["amount_php"].sum().reset_index()
    fig5 = px.line(trend, x="month", y="amount_php", markers=True)
    st.plotly_chart(fig5, use_container_width=True)
    st.caption("Watch for the December seasonal spike — built into the synthetic generator.")

with col6:
    st.subheader("Remittance channel mix")
    chan = r["channel"].value_counts().reset_index()
    chan.columns = ["channel", "transactions"]
    fig6 = px.pie(chan, names="channel", values="transactions", hole=0.4)
    st.plotly_chart(fig6, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Investor view
# ---------------------------------------------------------------------------
st.subheader("Investor capital — UAE side")
inv_col1, inv_col2 = st.columns([2, 3])

with inv_col1:
    by_city = investors.groupby("city")["capital_aed"].sum().reset_index()
    fig7 = px.bar(by_city, x="city", y="capital_aed", labels={"capital_aed": "Capital (AED)"})
    st.plotly_chart(fig7, use_container_width=True)

with inv_col2:
    fig8 = px.scatter(
        investors, x="tenor_months", y="quoted_annual_rate_pct",
        color="product_type", size="capital_aed",
        labels={"tenor_months": "Tenor (months)", "quoted_annual_rate_pct": "Quoted annual rate (%)"},
        hover_data=["name", "city"],
    )
    st.plotly_chart(fig8, use_container_width=True)
    st.caption("Fixed Note vs. Profit Share products, by tenor and quoted rate.")

st.divider()

# ---------------------------------------------------------------------------
# Raw tables
# ---------------------------------------------------------------------------
with st.expander("📄 Browse raw tables"):
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Borrowers", "Loans", "Remittances", "Repayments", "Investors"]
    )
    with tab1:
        st.dataframe(b, use_container_width=True)
    with tab2:
        st.dataframe(l, use_container_width=True)
    with tab3:
        st.dataframe(r, use_container_width=True)
    with tab4:
        st.dataframe(repayments[repayments["loan_id"].isin(l["loan_id"])], use_container_width=True)
    with tab5:
        st.dataframe(investors, use_container_width=True)

st.caption(
    "Generated with generate_data.py (seeded, reproducible). Regenerate anytime with "
    "`python3 generate_data.py` to get a fresh sample."
)
