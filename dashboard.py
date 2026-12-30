from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False


def resolve_data_path(rel_path: str) -> Path:
    base = Path(__file__).resolve().parent
    candidates = [
        base / rel_path,
        base / Path(rel_path).name,
        base.parent / rel_path,
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

st.set_page_config(
    page_title="PathoCast AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top left, #0f172a 0%, #060b16 60%, #04070f 100%);
        color: #e2e8f0;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(15,23,42,0.92), rgba(30,41,59,0.72));
        border: 1px solid rgba(56,189,248,0.28);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }
    .kpi-box {
        background: rgba(15,23,42,0.85);
        border: 1px solid rgba(148,163,184,0.22);
        border-radius: 14px;
        padding: 14px 18px;
    }
    .kpi-label { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi-val { font-size: 28px; font-weight: 700; color: #38bdf8; margin-top: 4px; }
    .kpi-sub { font-size: 12px; color: #cbd5e1; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)

base_dir = Path(__file__).resolve().parent
data_dir = base_dir.parent / "DATA"
splits_dir = base_dir / "zip2_clean"
results_dir = base_dir / "results"
feat_dir = base_dir / "features_ecoli"

@st.cache_data(show_spinner="Loading AMR datasets...")
def load_csv(path_str: str, low_memory: bool = True):
    p = Path(path_str)
    if not p.exists():
        return None, f"Missing: {p}"
    try:
        return pd.read_csv(p, low_memory=low_memory), None
    except Exception as e:
        return None, f"{p.name}: {e}"

summary_df, err_sum = load_csv(str(results_dir / "summary_metrics.csv"))
tr_df, err_tr = load_csv(str(splits_dir / "ast_train.csv"))
te_df, err_te = load_csv(str(splits_dir / "ast_test.csv"))
df_5org, err_5org = load_csv(str(data_dir / "pakistan_ebi_5org.csv"))
df_iso, err_iso = load_csv(str(data_dir / "isolates.csv"), low_memory=False)

ast_all = None
if tr_df is not None and te_df is not None:
    t1 = tr_df.copy(); t1["split_set"] = "train"
    t2 = te_df.copy(); t2["split_set"] = "test"
    ast_all = pd.concat([t1, t2], ignore_index=True)
    if "y_binary" in ast_all.columns:
        ast_all["y_num"] = pd.to_numeric(ast_all["y_binary"], errors="coerce")
    if "collection_year" in ast_all.columns:
        num = pd.to_numeric(ast_all["collection_year"], errors="coerce")
        dt_yr = pd.to_datetime(ast_all["collection_year"].astype(str), errors="coerce").dt.year
        yr = num.fillna(dt_yr)
        ast_all["year_clean"] = yr.where((yr >= 1990) & (yr <= 2035))

# Header
st.markdown("""
<div class="hero-card">
    <div style="font-size:12px;color:#38bdf8;font-weight:600;letter-spacing:0.08em;">PITCH DECK LIVE DEMO • PAKISTAN SURVEILLANCE</div>
    <h2 style="margin:4px 0 6px 0;color:#f8fafc;">PathoCast AI ? AMR Surveillance & 2031 Forecasting</h2>
    <div style="color:#94a3b8;font-size:14px;">
        Leak-free baseline models on 3 AST-labeled organisms + 5-organism raw EBI/NCBI surveillance audit.
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.header("Executive Controls")
target_year = int(st.sidebar.number_input("Forecast Target Year", min_value=2026, max_value=2040, value=2031, step=1))
if st.sidebar.button("Clear Cache & Reload", width="stretch"):
    st.cache_data.clear()
    st.rerun()

org_choices = ["All"]
if ast_all is not None and "organism" in ast_all.columns:
    org_choices += sorted(ast_all["organism"].dropna().astype(str).unique().tolist())
sel_org = st.sidebar.selectbox("AST Organism Filter", org_choices)

track_choices = ["All"]
if summary_df is not None and "track" in summary_df.columns:
    track_choices += sorted(summary_df["track"].dropna().astype(str).unique().tolist())
sel_track = st.sidebar.selectbox("Model Track Filter", track_choices)

# Top KPIs
best_auc = summary_df["roc_auc"].max() if (summary_df is not None and "roc_auc" in summary_df.columns) else np.nan
best_f1 = summary_df["f1"].max() if (summary_df is not None and "f1" in summary_df.columns) else np.nan
ast_rows = len(ast_all) if ast_all is not None else 0
iso_rows = len(df_iso) if df_iso is not None else 0

k1, k2, k3, k4 = st.columns(4)
for box, lbl, val, sub in [
    (k1, "AST Split Rows", f"{ast_rows:,}", f"{ast_all['organism'].nunique()} organisms (includes Salmonella & Pseudomonas)" if ast_all is not None else "3 organisms"),
    (k2, "Raw Isolates Audited", f"{iso_rows:,}", "Includes Salmonella & Pseudomonas raw coverage"),
    (k3, "Peak ROC-AUC", f"{best_auc:.4f}" if pd.notna(best_auc) else "N/A", "K. pneumoniae metadata baseline"),
    (k4, "Peak F1 Score", f"{best_f1:.4f}" if pd.notna(best_f1) else "N/A", "Baseline evaluation summary"),
]:
    box.markdown(f'<div class="kpi-box"><div class="kpi-label">{lbl}</div><div class="kpi-val">{val}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)

st.write("")

tab_forecast, tab_models, tab_5org, tab_predict, tab_sources = st.tabs([
    f"📈 {target_year} Forecasting",
    "🤖 Models (ROC-AUC & F1)",
    "🦠 5-Organism Raw Coverage",
    "🎯 Interactive Prediction",
    "📁 Data Sources & Caveats",
])

def compute_forecast(df_org: pd.DataFrame, target_yr: int):
    sub = df_org.dropna(subset=["y_num", "year_clean"]).copy()
    sub["year_clean"] = sub["year_clean"].astype(int)
    if sub.empty:
        return None, None
    grp = sub.groupby("year_clean")["y_num"].agg(["count", "mean"]).sort_index()
    years = grp.index.to_numpy(dtype=float)
    rates = grp["mean"].to_numpy(dtype=float) * 100.0
    if len(years) >= 2 and np.ptp(years) > 0:
        slope, intercept = np.polyfit(years, rates, 1)
        proj = float(np.clip(intercept + slope * target_yr, 0.0, 100.0))
        fut_yrs = list(range(int(years.max()) + 1, target_yr + 1))
        fut_vals = [float(np.clip(intercept + slope * y, 0.0, 100.0)) for y in fut_yrs]
        mode = "Linear trend (exploratory)"
    else:
        proj = float(np.clip(rates[-1], 0.0, 100.0))
        fut_yrs = list(range(int(years.max()) + 1, target_yr + 1))
        fut_vals = [proj for _ in fut_yrs]
        mode = "Single-year flat fallback"
    return (
        pd.DataFrame({"year": grp.index.astype(int), "n": grp["count"].values, "observed_pct": np.round(rates, 2)}),
        pd.DataFrame({"year": fut_yrs, "forecast_pct": np.round(fut_vals, 2)}),
        {"min_year": int(years.min()), "max_year": int(years.max()), "latest_pct": round(float(rates[-1]), 2), f"proj_{target_yr}_pct": round(proj, 2), "mode": mode},
    )

# --- TAB 1: 2031 FORECASTING ---
with tab_forecast:
    if ast_all is not None and "year_clean" in ast_all.columns:
        orgs = sorted(ast_all["organism"].dropna().astype(str).unique().tolist())
        summary_rows = []
        curves = {}
        for o in orgs:
            res = compute_forecast(ast_all[ast_all["organism"] == o], target_year)
            if res[0] is not None:
                hist, fut, meta = res
                curves[o] = (hist, fut, meta)
                summary_rows.append({"organism": o, **meta})
        if summary_rows:
            ftbl = pd.DataFrame(summary_rows)
            st.subheader(f"Projected Resistance Summary ({target_year})")
            st.dataframe(ftbl, width="stretch")

            if HAS_PLOTLY:
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(name="Latest Observed %", x=ftbl["organism"], y=ftbl["latest_pct"], marker_color="#38bdf8"))
                fig_bar.add_trace(go.Bar(name=f"{target_year} Linear Projection %", x=ftbl["organism"], y=ftbl["proj_" + str(target_year) + "_pct"], marker_color="#f59e0b"))
                fig_bar.update_layout(barmode="group", template="plotly_dark", height=380, yaxis_title="Resistance %")
                st.plotly_chart(fig_bar, width="stretch")

                fig_line = go.Figure()
                palette = ["#38bdf8", "#a78bfa", "#34d399"]
                target_orgs = orgs if sel_org == "All" else [sel_org]
                for idx, o in enumerate(target_orgs):
                    if o not in curves:
                        continue
                    hist, fut, _ = curves[o]
                    col = palette[idx % len(palette)]
                    fig_line.add_trace(go.Scatter(x=hist["year"], y=hist["observed_pct"], mode="lines+markers", name=f"{o} (Observed)", line=dict(color=col, width=3)))
                    # Connect last observed point to forecast
                    conn_x = [int(hist["year"].iloc[-1])] + fut["year"].tolist()
                    conn_y = [float(hist["observed_pct"].iloc[-1])] + fut["forecast_pct"].tolist()
                    fig_line.add_trace(go.Scatter(x=conn_x, y=conn_y, mode="lines+markers", name=f"{o} ({target_year} Forecast)", line=dict(color=col, width=2.5, dash="dash")))
                fig_line.update_layout(template="plotly_dark", height=440, yaxis_title="Resistance %", xaxis_title="Year")
                st.plotly_chart(fig_line, width="stretch")
            else:
                st.bar_chart(ftbl.set_index("organism")[["latest_pct", f"proj_{target_year}_pct"]])
        st.caption("Disclaimer: Linear extrapolation on historical AST splits is exploratory — not a clinical or epidemiological guarantee.")
    else:
        st.warning("No valid collection_year found in AST splits.")

# --- TAB 2: MODELS ---
with tab_models:
    if err_sum:
        st.error(err_sum)
    else:
        m = summary_df.copy()
        if sel_org != "All":
            m = m[m["organism"] == sel_org]
        if sel_track != "All":
            m = m[m["track"] == sel_track]

        if "track" in summary_df.columns:
            for _, r in summary_df[summary_df["track"] == "caveat_only"].iterrows():
                st.warning(f"Caveat — {r['organism']} (train={r['n_train']}, test={r['n_test']}): {r.get('note', 'All resistant; AUC undefined')}")

        scored = m.dropna(subset=["roc_auc", "f1"]).copy()
        if not scored.empty:
            scored["label"] = scored["organism"] + " | " + scored["track"] + " | " + scored["model"]
            if HAS_PLOTLY:
                fig_m = go.Figure()
                fig_m.add_trace(go.Bar(name="ROC-AUC", x=scored["label"], y=scored["roc_auc"], marker_color="#38bdf8"))
                fig_m.add_trace(go.Bar(name="F1 Score", x=scored["label"], y=scored["f1"], marker_color="#34d399"))
                if "accuracy" in scored.columns:
                    fig_m.add_trace(go.Bar(name="Accuracy", x=scored["label"], y=scored["accuracy"], marker_color="#fbbf24"))
                fig_m.update_layout(barmode="group", template="plotly_dark", height=420, yaxis=dict(range=[0, 1.05]))
                st.plotly_chart(fig_m, width="stretch")
            else:
                st.bar_chart(scored.set_index("label")[["roc_auc", "f1"]])
        st.dataframe(m, width="stretch")

# --- TAB 3: 5-ORGANISM RAW COVERAGE ---
with tab_5org:
    orgs_now = sorted(ast_all["organism"].dropna().unique().tolist()) if ast_all is not None else []
    st.success(f"AST splits now include {len(orgs_now)} organisms: " + ", ".join(orgs_now) + ". Raw files still shown for broader surveillance context.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("DATA\\pakistan_ebi_5org.csv")
        if err_5org:
            st.error(err_5org)
        else:
            vc5 = df_5org["organism"].value_counts(dropna=False).rename_axis("organism").reset_index(name="rows")
            if HAS_PLOTLY:
                st.plotly_chart(px.bar(vc5, x="rows", y="organism", orientation="h", template="plotly_dark", color="rows"), width="stretch")
            st.dataframe(vc5, width="stretch")
    with c2:
        st.subheader("DATA\\isolates.csv (#Organism group)")
        if err_iso:
            st.error(err_iso)
        else:
            vci = df_iso["#Organism group"].value_counts(dropna=False).head(8).rename_axis("organism").reset_index(name="rows")
            if HAS_PLOTLY:
                st.plotly_chart(px.bar(vci, x="rows", y="organism", orientation="h", template="plotly_dark", color="rows"), width="stretch")
            st.dataframe(vci, width="stretch")

# --- TAB 4: INTERACTIVE PREDICTION ---
with tab_predict:
    if ast_all is not None:
        orgs = sorted(ast_all["organism"].dropna().astype(str).unique().tolist())
        p_org = st.selectbox("Organism", orgs, key="p_org")
        sub = ast_all[ast_all["organism"] == p_org].dropna(subset=["y_num"])
        p_ab = "All"
        if "antibiotic" in sub.columns:
            abs_list = ["All"] + sorted(sub["antibiotic"].dropna().astype(str).unique().tolist())
            p_ab = st.selectbox("Antibiotic", abs_list, key="p_ab")
            if p_ab != "All":
                sub_ab = sub[sub["antibiotic"] == p_ab]
                if len(sub_ab) > 0:
                    sub = sub_ab
        rate = float(sub["y_num"].mean() * 100) if len(sub) else np.nan
        st.metric("Historical Resistance Rate (Empirical Baseline)", f"{rate:.1f}%" if pd.notna(rate) else "N/A")
        st.caption(f"Based on {len(sub)} AST rows for {p_org} / {p_ab}.")

# --- TAB 5: DATA SOURCES & CAVEATS ---
with tab_sources:
    files = [
        splits_dir / "ast_train.csv", splits_dir / "ast_test.csv",
        feat_dir / "X_train.csv", feat_dir / "X_test.csv",
        results_dir / "ecoli_baseline_metrics.csv", results_dir / "summary_metrics.csv",
        data_dir / "pakistan_ebi_5org.csv", data_dir / "isolates.csv",
        data_dir / "pakistan_ebi_salmonella_enterica.csv", data_dir / "asts.xlsx",
    ]
    st.dataframe(pd.DataFrame([{"file": str(p), "exists": p.exists(), "size_kb": round(p.stat().st_size/1024, 2) if p.exists() else 0.0} for p in files]), width="stretch")
