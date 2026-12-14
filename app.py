"""
app.py - Data Mining-Based Agricultural Post-Harvest Loss Prediction and Storage
Monitoring System in Bunawan, Agusan del Sur  (Streamlit + Plotly)

Run:  streamlit run app.py
"""
import io
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from generate_data import generate_synthetic_data

st.set_page_config(page_title="Bunawan Post-Harvest Loss DSS", page_icon="🌾", layout="wide")

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
DATA_FILE = Path(__file__).with_name("bunawan_postharvest.csv")
REQUIRED = ["barangay", "season_year", "crop_type", "harvest_volume_kg", "drying_method", "storage_type",
            "storage_duration_days", "handling_method", "moisture_level_percent", "volume_lost_kg"]
NUM_COLS = ["harvest_volume_kg", "storage_duration_days", "moisture_level_percent", "volume_lost_kg"]
CAT_COLS = ["barangay", "season_year", "crop_type", "drying_method", "storage_type", "handling_method"]
LEVELS = ["Low", "Medium", "High"]
LOSS_COLORS = {"Low": "#2e9e5b", "Medium": "#f0a202", "High": "#d1495b"}
ALERT_ORDER = ["OK", "Watch", "High", "Critical"]
ALERT_COLORS = {"OK": "#2e9e5b", "Watch": "#f0a202", "High": "#e07a1f", "Critical": "#d1495b"}
DRYING_CROPS = ["Rice", "Corn", "Coconut"]            # crops where drying before storage is expected
NA_VALUES = ["", "NA", "N/A", "NaN", "nan", "NULL", "null"]   # "None" is a real drying_method value

F_NUM = ["harvest_volume_kg", "storage_duration_days", "moisture_level_percent"]
F_CAT = ["barangay", "crop_type", "drying_method", "storage_type", "handling_method", "season"]
FEATURES = F_NUM + F_CAT      # volume_lost_kg / loss_percentage are NOT features (they define the target)

# ASSUMED default alert limits per crop - confirm with MAO / PHilMech guidelines and edit in the sidebar
DEFAULT_RULES = pd.DataFrame({
    "crop_type": ["Rice", "Corn", "Coconut", "Banana", "Vegetables"],
    "max_duration_days": [90, 90, 60, 7, 5],
    "max_moisture_pct": [14.0, 14.0, 8.0, np.nan, np.nan],   # blank = not applied (fresh produce)
})


# ----------------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------------
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(df: pd.DataFrame):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def loss_rate(df: pd.DataFrame, col: str) -> pd.Series:
    """Loss rate % (total lost / total harvested) per group."""
    g = df.groupby(col)[["volume_lost_kg", "harvest_volume_kg"]].sum()
    return g["volume_lost_kg"] / g["harvest_volume_kg"] * 100


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# DATA LOADING & PREPROCESSING
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file_bytes: Optional[bytes]) -> pd.DataFrame:
    """Uploaded CSV > local CSV > freshly generated synthetic data."""
    if file_bytes is not None:
        return pd.read_csv(io.BytesIO(file_bytes), keep_default_na=False, na_values=NA_VALUES)
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE, keep_default_na=False, na_values=NA_VALUES)
    return generate_synthetic_data()


def clean_text(raw: pd.DataFrame) -> pd.DataFrame:
    """Trim text, unify case, blanks -> NaN (no imputation yet)."""
    df = raw.copy()
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT_COLS:
        s = df[c].astype("object").where(df[c].notna(), np.nan)
        s = s.map(lambda v: str(v).strip() if isinstance(v, str) else v)
        df[c] = s.replace({"": np.nan})
        if c != "season_year":
            df[c] = df[c].str.title()
    return df


def missing_report(raw: pd.DataFrame) -> pd.DataFrame:
    m = clean_text(raw).isna().sum().astype(int).rename("missing").to_frame()
    m["percent"] = (m["missing"] / len(raw) * 100).round(2)
    return m.reset_index().rename(columns={"index": "column"})


@st.cache_data(show_spinner=False)
def preprocess(raw: pd.DataFrame, low_cut: float, high_cut: float) -> pd.DataFrame:
    """Clean, impute, compute loss_percentage and loss_level."""
    df = clean_text(raw)
    # Rows we cannot compute a loss rate for are dropped (never impute the target ingredients)
    df = df.dropna(subset=["harvest_volume_kg", "volume_lost_kg"])
    df = df[df["harvest_volume_kg"] > 0].copy()

    for c in ["barangay", "season_year", "crop_type", "drying_method", "storage_type", "handling_method"]:
        df[c] = df[c].fillna(df[c].mode().iloc[0] if df[c].notna().any() else "Unknown")
    for c in ["storage_duration_days", "moisture_level_percent"]:       # crop-specific median, then overall
        df[c] = df[c].fillna(df.groupby("crop_type")[c].transform("median")).fillna(df[c].median())
    df["storage_duration_days"] = df["storage_duration_days"].clip(lower=0)

    df["volume_lost_kg"] = np.minimum(df["volume_lost_kg"].clip(lower=0), df["harvest_volume_kg"])
    df["loss_percentage"] = df["volume_lost_kg"] / df["harvest_volume_kg"] * 100
    df["loss_level"] = np.select([df["loss_percentage"] < low_cut, df["loss_percentage"] < high_cut],
                                 ["Low", "Medium"], "High")
    df["year"] = pd.to_numeric(df["season_year"].str.extract(r"(\d{4})")[0], errors="coerce")
    df["season"] = df["season_year"].str.extract(r"(?i)(wet|dry)")[0].str.title().fillna("All")
    return df.reset_index(drop=True)


def compute_alerts(df: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Rule-based storage risk flags per record."""
    r = rules.set_index("crop_type")
    max_dur = df["crop_type"].map(r["max_duration_days"])
    max_moist = df["crop_type"].map(r["max_moisture_pct"])
    out = df.copy()
    out["f_long"] = (out["storage_duration_days"] > max_dur.fillna(np.inf))
    out["f_moist"] = (out["moisture_level_percent"] > max_moist.fillna(np.inf))
    out["f_open"] = out["storage_type"] == "Open Storage"
    out["f_nodry"] = (out["drying_method"] == "None") & out["crop_type"].isin(DRYING_CROPS)
    out["alert_score"] = out[["f_long", "f_moist", "f_open", "f_nodry"]].sum(axis=1)
    out["alert_level"] = pd.cut(out["alert_score"], [-1, 0, 1, 2, 9], labels=ALERT_ORDER).astype(str)
    names = {"f_long": "long storage", "f_moist": "high moisture", "f_open": "open storage", "f_nodry": "no drying"}
    out["alert_reasons"] = out[list(names)].apply(lambda row: ", ".join(names[k] for k in names if row[k]), axis=1)
    return out


# ----------------------------------------------------------------------------
# DATA MINING: CLASSIFICATION
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Training Decision Tree and Random Forest...")
def train_models(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["loss_level"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    def make_pre():
        return ColumnTransformer([("num", "passthrough", F_NUM),
                                  ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), F_CAT)])

    models = {"Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
              "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)}
    out = {"metrics": [], "cm": {}, "importance": {}, "split": (len(X_tr), len(X_te)), "rules": "", "rf": None}
    for name, clf in models.items():
        pipe = Pipeline([("pre", make_pre()), ("clf", clf)]).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        out["metrics"].append({
            "Model": name, "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_te, pred, average="weighted", zero_division=0),
            "F1-score": f1_score(y_te, pred, average="weighted", zero_division=0)})
        out["cm"][name] = confusion_matrix(y_te, pred, labels=LEVELS)
        names = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
        imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
        agg = {}
        for n, v in imp.items():                         # sum one-hot columns back to the original feature
            base = next((c for c in F_CAT if n.startswith(c + "_")), n)
            agg[base] = agg.get(base, 0) + v
        out["importance"][name] = (pd.Series(agg).sort_values(ascending=False).rename("importance")
                                   .reset_index().rename(columns={"index": "feature"}))
        if name == "Decision Tree":
            out["rules"] = export_text(pipe.named_steps["clf"], feature_names=names, decimals=2)
        else:
            out["rf"] = pipe                              # kept for the loss predictor
    out["metrics"] = pd.DataFrame(out["metrics"]).round(3)
    return out


# ----------------------------------------------------------------------------
# DATA MINING: CLUSTERING (harvest and storage conditions)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Clustering harvest and storage conditions...")
def run_kmeans(df: pd.DataFrame) -> dict:
    X = pd.DataFrame({"log_volume": np.log1p(df["harvest_volume_kg"]),
                      "duration": df["storage_duration_days"],
                      "moisture": df["moisture_level_percent"]})
    X = X.join(pd.get_dummies(df[["crop_type", "storage_type", "drying_method", "handling_method"]]).astype(float))
    Xs = StandardScaler().fit_transform(X)                # scaling is required for K-Means
    ks = list(range(2, 9))
    inertia, sil = [], []
    for k in ks:
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        inertia.append(m.inertia_)
        sil.append(silhouette_score(Xs, m.labels_))
    best_k = ks[int(np.argmax(sil))]                       # highest Silhouette Score
    d = df.copy()
    d["cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(Xs)

    rate = loss_rate(d, "cluster")
    order = rate.sort_values(ascending=False).index.tolist()
    tags = {}
    for rank, c in enumerate(order):
        suffix = "Highest Loss" if rank == 0 else ("Lowest Loss" if rank == len(order) - 1 else "Moderate Loss")
        tags[c] = f"Cluster {c} - {suffix}"
    d["cluster_label"] = d["cluster"].map(tags)

    prof = (d.groupby("cluster_label")
            .agg(lots=("barangay", "size"), harvest_kg=("harvest_volume_kg", "sum"), lost_kg=("volume_lost_kg", "sum"),
                 avg_duration_days=("storage_duration_days", "mean"), avg_moisture=("moisture_level_percent", "mean"),
                 pct_open_storage=("storage_type", lambda s: (s == "Open Storage").mean() * 100),
                 top_crop=("crop_type", lambda s: s.mode().iloc[0]),
                 top_storage=("storage_type", lambda s: s.mode().iloc[0]),
                 top_drying=("drying_method", lambda s: s.mode().iloc[0]))
            .reset_index())
    prof["loss_rate_pct"] = prof["lost_kg"] / prof["harvest_kg"] * 100
    prof = prof.round(2).sort_values("loss_rate_pct", ascending=False)

    xy = PCA(n_components=2, random_state=42).fit_transform(Xs)
    d["pc1"], d["pc2"] = xy[:, 0], xy[:, 1]
    return {"ks": ks, "inertia": inertia, "sil": sil, "best_k": best_k, "prof": prof,
            "data": d[["cluster_label", "pc1", "pc2", "crop_type"]], "worst": tags[order[0]]}


# ----------------------------------------------------------------------------
# DECISION SUPPORT HELPERS
# ----------------------------------------------------------------------------
def _norm(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0


def storage_limits(df: pd.DataFrame, high_cut: float):
    """Average loss by storage-duration quartile per crop; first bin whose average loss reaches 'High'."""
    rows, curve = [], []
    for crop, g in df.groupby("crop_type"):
        if len(g) < 24 or g["storage_duration_days"].nunique() < 4:
            continue
        g = g.assign(bin=pd.qcut(g["storage_duration_days"], 4, duplicates="drop"))
        b = g.groupby("bin", observed=True).agg(avg_days=("storage_duration_days", "mean"),
                                                avg_loss=("loss_percentage", "mean"),
                                                lo=("storage_duration_days", "min"),
                                                hi=("storage_duration_days", "max"), n=("bin", "size")).reset_index()
        for _, r in b.iterrows():
            curve.append({"crop_type": crop, "avg_days": r["avg_days"], "avg_loss": r["avg_loss"]})
        hit = b[b["avg_loss"] >= high_cut]
        rows.append({"crop_type": crop, "records": len(g),
                     "avg_loss_shortest_bin_%": round(b["avg_loss"].iloc[0], 1),
                     "avg_loss_longest_bin_%": round(b["avg_loss"].iloc[-1], 1),
                     "average_loss_reaches_High_at": (f"~{int(hit.iloc[0]['lo'])}+ days" if len(hit)
                                                      else "not reached in observed range")})
    return pd.DataFrame(rows), pd.DataFrame(curve)


def what_if(df: pd.DataFrame) -> pd.DataFrame:
    """Association-based estimate of kg that could be saved if risky practices matched better practices."""
    out = []

    def saved(mask, ref_mask, label):
        ref = df[ref_mask].groupby("crop_type")["loss_percentage"].mean()
        sub = df[mask]
        gap = (sub["loss_percentage"] - sub["crop_type"].map(ref)).clip(lower=0).fillna(0)
        kg = float((gap * sub["harvest_volume_kg"] / 100).sum())
        out.append({"improvement": label, "lots_affected": int(mask.sum()), "estimated_kg_saved": round(kg, 0)})

    saved(df["storage_type"] == "Open Storage", df["storage_type"] != "Open Storage",
          "Move open storage -> sack / warehouse / cooperative facility")
    need = df["crop_type"].isin(DRYING_CROPS)
    saved((df["drying_method"] == "None") & need, (df["drying_method"] != "None") & need,
          "Dry before storage (sun drying pad / mechanical dryer)")
    saved(df["handling_method"] == "Rough", df["handling_method"] != "Rough",
          "Improve handling (clean sacks, crates, trained handlers)")
    res = pd.DataFrame(out)
    total = df["volume_lost_kg"].sum()
    res["share_of_total_loss_%"] = (res["estimated_kg_saved"] / total * 100).round(1) if total > 0 else 0
    return res


def barangay_priority(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(high=(df["loss_level"] == "High").astype(int), flagged=(df["alert_score"] >= 2).astype(int),
                  open_=(df["storage_type"] == "Open Storage").astype(int),
                  nodry=((df["drying_method"] == "None") & df["crop_type"].isin(DRYING_CROPS)).astype(int),
                  longs=df["f_long"].astype(int), moist=df["f_moist"].astype(int),
                  rough=(df["handling_method"] == "Rough").astype(int))
    g = d.groupby("barangay")
    s = g.agg(lots=("barangay", "size"), harvest_kg=("harvest_volume_kg", "sum"), lost_kg=("volume_lost_kg", "sum"),
              pct_high_loss=("high", "mean"), pct_flagged=("flagged", "mean"), pct_open=("open_", "mean"),
              pct_no_drying=("nodry", "mean"), pct_long=("longs", "mean"), pct_moist=("moist", "mean"),
              pct_rough=("rough", "mean")).reset_index()
    for c in [c for c in s.columns if c.startswith("pct_")]:
        s[c] *= 100
    s["loss_rate_pct"] = s["lost_kg"] / s["harvest_kg"] * 100
    s["priority_index"] = 100 * (0.5 * _norm(s["loss_rate_pct"]) + 0.3 * _norm(s["pct_high_loss"])
                                 + 0.2 * _norm(s["pct_flagged"]))
    s = s.sort_values("priority_index", ascending=False).reset_index(drop=True)
    s.insert(0, "rank", s.index + 1)
    s["tier"] = pd.cut(s["priority_index"], [-1, 33, 66, 101],
                       labels=["Priority 3 (Monitor)", "Priority 2 (High)", "Priority 1 (Critical)"]).astype(str)
    return s


def recommend(row, df: pd.DataFrame) -> str:
    sub = df[df["barangay"] == row["barangay"]]
    worst_crop = sub.groupby("crop_type")["loss_percentage"].mean().idxmax()
    acts = [f"Focus crop: {worst_crop} (highest average loss here)"]
    if row["pct_open"] >= 30:
        acts.append("Storage: replace open storage with sacks, warehouse or cooperative facility space")
    if row["pct_no_drying"] >= 15:
        acts.append("Drying: provide drying pads or mechanical-dryer access before storage")
    if row["pct_moist"] >= 20:
        acts.append("Moisture: test moisture before storage (moisture meters at MAO / cooperatives)")
    if row["pct_long"] >= 20:
        acts.append("Duration: sell, mill or rotate stock before the crop's storage limit")
    if row["pct_rough"] >= 25:
        acts.append("Handling: train farmers on careful handling and clean packaging")
    if len(acts) == 1:
        acts.append("Maintain current practices and keep monitoring")
    return " | ".join(acts)


# ----------------------------------------------------------------------------
# SIDEBAR: DATA SOURCE, SETTINGS, FILTERS
# ----------------------------------------------------------------------------
st.sidebar.title("🌾 Post-Harvest Loss DSS")
upload = st.sidebar.file_uploader("Upload your real CSV (optional)", type="csv")
st.sidebar.caption("Required columns: " + ", ".join(REQUIRED))

raw = load_data(upload.getvalue() if upload else None)
bad = [c for c in REQUIRED if c not in raw.columns]
if bad:
    st.error(f"Your CSV is missing required columns: {bad}")
    st.stop()
if upload is None:
    st.sidebar.info("Using SYNTHETIC demo data (not real records).")

with st.sidebar.expander("Loss level cut-offs (% of harvest)"):
    low_cut = st.number_input("Low if loss below (%)", 1.0, 30.0, 6.0, 0.5)
    high_cut = st.number_input("High if loss at or above (%)", 2.0, 60.0, 14.0, 0.5)
if high_cut <= low_cut:
    st.sidebar.error("High cut-off must be greater than the Low cut-off.")
    st.stop()
with st.sidebar.expander("Storage alert limits (assumed defaults)"):
    rules = st.data_editor(DEFAULT_RULES, hide_index=True, disabled=["crop_type"])
    st.caption("Confirm limits with MAO / PHilMech guidance. Blank moisture = not applied.")

df = preprocess(raw[REQUIRED], float(low_cut), float(high_cut))
if len(df) < 40:
    st.error("Not enough valid rows after cleaning (need at least 40).")
    st.stop()
if df["loss_level"].value_counts().min() < 3:
    st.error("One loss level has fewer than 3 records - adjust the cut-offs in the sidebar.")
    st.stop()

st.sidebar.header("Filters")
f_brgy = st.sidebar.multiselect("Barangay", sorted(df["barangay"].unique()))
f_crop = st.sidebar.multiselect("Crop type", sorted(df["crop_type"].unique()))
f_year = st.sidebar.multiselect("Season / Year", sorted(df["season_year"].unique()))
f_store = st.sidebar.multiselect("Storage type", sorted(df["storage_type"].unique()))
f_dry = st.sidebar.multiselect("Drying method", sorted(df["drying_method"].unique()))
f_loss = st.sidebar.multiselect("Loss level", LEVELS)
st.sidebar.caption("Empty filter = all values. Models are trained on all cleaned records.")

dff = df.copy()
for col, sel in [("barangay", f_brgy), ("crop_type", f_crop), ("season_year", f_year),
                 ("storage_type", f_store), ("drying_method", f_dry), ("loss_level", f_loss)]:
    if sel:
        dff = dff[dff[col].isin(sel)]
if dff.empty:
    st.warning("No records match the selected filters.")
    st.stop()

res = train_models(df)
best = res["metrics"].sort_values("Accuracy", ascending=False).iloc[0]
km = run_kmeans(df)
dff = compute_alerts(dff, rules)
bprio = barangay_priority(dff)
bprio["recommended_action"] = bprio.apply(lambda r: recommend(r, dff), axis=1)
whatif = what_if(dff)

# ----------------------------------------------------------------------------
# HEADER + KPI CARDS
# ----------------------------------------------------------------------------
total_h, total_l = dff["harvest_volume_kg"].sum(), dff["volume_lost_kg"].sum()
st.title("Post-Harvest Loss Prediction & Storage Monitoring - Bunawan, Agusan del Sur")
st.caption("Data mining-based decision support for farmers and the Municipal Agriculture Office (MAO)")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total harvest", f"{total_h / 1000:,.1f} t")
k2.metric("Total loss", f"{total_l / 1000:,.1f} t")
k3.metric("Overall loss rate", f"{total_l / total_h * 100:.1f}%")
k4.metric(f"Best model accuracy ({best['Model']})", f"{best['Accuracy'] * 100:.1f}%")

tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Storage Monitoring",
                "4 Interactive Visualization", "5 Interpretation & Insights",
                "6 Decision Support & Reporting", "7 Capstone Deliverables"])

# ----------------------------------------------------------------------------
# TAB 1: DATA EXPLORATION
# ----------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (raw)", len(raw))
    c2.metric("Rows used", len(df))
    c3.metric("Barangays", df["barangay"].nunique())
    c4.metric("Crops", df["crop_type"].nunique())
    st.dataframe(dff[REQUIRED + ["loss_percentage", "loss_level"]].round(2).head(20), hide_index=True)
    st.subheader("Summary statistics")
    st.dataframe(dff[["harvest_volume_kg", "storage_duration_days", "moisture_level_percent",
                      "volume_lost_kg", "loss_percentage"]].describe().T.round(2))

    st.subheader("Distributions")
    a, b = st.columns(2)
    with a:
        show(px.histogram(dff, x="loss_percentage", nbins=30, color="loss_level", color_discrete_map=LOSS_COLORS,
                          title="Loss percentage"))
        show(px.histogram(dff, x="storage_duration_days", nbins=30, color="crop_type", title="Storage duration (days)"))
        show(px.histogram(dff, x="crop_type", color="crop_type", title="Lots by crop"))
    with b:
        show(px.histogram(dff, x="harvest_volume_kg", nbins=30, title="Harvest volume (kg)"))
        show(px.box(dff, x="crop_type", y="moisture_level_percent", color="crop_type",
                    title="Moisture level by crop (fresh produce is naturally high)"))
        show(px.histogram(dff, x="storage_type", color="storage_type", title="Lots by storage type"))

    st.subheader("Missing-value analysis (raw data, before imputation)")
    mr = missing_report(raw[REQUIRED])
    a, b = st.columns([1, 2])
    with a:
        table(mr)
    with b:
        show(px.bar(mr, x="column", y="percent", title="% missing per column"))
    st.caption("Handling: rows missing harvest volume or volume lost are dropped (loss rate cannot be computed); "
               "duration and moisture -> crop median; categorical -> most frequent value.")

# ----------------------------------------------------------------------------
# TAB 2: DATA MINING ANALYSIS
# ----------------------------------------------------------------------------
with tabs[1]:
    st.info(f"loss_percentage = volume_lost_kg / harvest_volume_kg x 100.  loss_level: Low < {low_cut:g}%, "
            f"Medium {low_cut:g}% to < {high_cut:g}%, High >= {high_cut:g}%. The loss columns are NOT used as model "
            "inputs, so there is no target leakage.")
    st.subheader("Classification: predicting loss_level")
    st.caption(f"80/20 stratified split (train={res['split'][0]}, test={res['split'][1]}), random_state=42. "
               "Weighted Precision / Recall / F1.")
    table(res["metrics"])
    mm = res["metrics"].melt(id_vars="Model", var_name="Metric", value_name="Score")
    show(px.bar(mm, x="Metric", y="Score", color="Model", barmode="group", range_y=[0, 1]))

    pick = st.radio("Show details for", list(res["cm"]), horizontal=True)
    a, b = st.columns(2)
    with a:
        cm = pd.DataFrame(res["cm"][pick], index=LEVELS, columns=LEVELS)
        show(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="Actual", color="Count"), title=f"Confusion matrix - {pick}"))
    with b:
        imp = res["importance"][pick].sort_values("importance")
        show(px.bar(imp, x="importance", y="feature", orientation="h", title=f"Feature importance - {pick}"))

    st.subheader("Decision Tree rules (max depth 4)")
    st.code(res["rules"], language="text")
    st.caption("Read top-down: each line is a yes/no test; 'class' at the end is the predicted loss level.")

    st.divider()
    st.subheader("Clustering: K-Means on harvest and storage conditions")
    st.caption("Features: harvest volume (log), storage duration, moisture, crop, storage type, drying, handling - all "
               "standardized. k = highest Silhouette Score; Elbow curve shown as supporting evidence. "
               "Because crop strongly shapes storage conditions, clusters often group by crop.")
    a, b = st.columns(2)
    with a:
        show(px.line(x=km["ks"], y=km["inertia"], markers=True, labels=dict(x="k", y="Inertia (WCSS)"),
                     title="Elbow Method"))
    with b:
        f2 = px.line(x=km["ks"], y=km["sil"], markers=True, labels=dict(x="k", y="Silhouette score"),
                     title="Silhouette Score")
        f2.add_vline(x=km["best_k"], line_dash="dash", line_color="red")
        show(f2)
    st.success(f"Selected k = {km['best_k']}  |  Highest-loss cluster: **{km['worst']}**")
    st.markdown("**Cluster profiles** (loss rate = total lost / total harvested)")
    table(km["prof"])
    show(px.scatter(km["data"], x="pc1", y="pc2", color="cluster_label", symbol="crop_type",
                    title="Clusters (2-D PCA view)", labels=dict(pc1="Component 1", pc2="Component 2")))

    st.divider()
    st.subheader("Loss predictor (Random Forest)")
    st.caption("Enter a harvest lot to estimate its loss level. Estimates reflect patterns in the loaded data only.")
    p1, p2, p3 = st.columns(3)
    with p1:
        i_crop = st.selectbox("Crop", sorted(df["crop_type"].unique()))
        i_brgy = st.selectbox("Barangay", sorted(df["barangay"].unique()))
        i_season = st.selectbox("Season", sorted(df["season"].unique()))
    with p2:
        i_dry = st.selectbox("Drying method", sorted(df["drying_method"].unique()))
        i_store = st.selectbox("Storage type", sorted(df["storage_type"].unique()))
        i_hand = st.selectbox("Handling method", sorted(df["handling_method"].unique()))
    with p3:
        ref = df[df["crop_type"] == i_crop]
        i_vol = st.number_input("Harvest volume (kg)", 1.0, 100000.0, float(ref["harvest_volume_kg"].median()))
        i_dur = st.number_input("Storage duration (days)", 0.0, 365.0, float(ref["storage_duration_days"].median()))
        i_moist = st.number_input("Moisture (%)", 0.0, 100.0, float(ref["moisture_level_percent"].median()))
    one = pd.DataFrame([{"harvest_volume_kg": i_vol, "storage_duration_days": i_dur,
                         "moisture_level_percent": i_moist, "barangay": i_brgy, "crop_type": i_crop,
                         "drying_method": i_dry, "storage_type": i_store, "handling_method": i_hand,
                         "season": i_season}])
    proba = pd.Series(res["rf"].predict_proba(one[FEATURES])[0], index=res["rf"].classes_).reindex(LEVELS).fillna(0)
    st.markdown(f"**Predicted loss level: {proba.idxmax()}**")
    show(px.bar(x=proba.index, y=proba.values, color=proba.index, color_discrete_map=LOSS_COLORS,
                labels=dict(x="Loss level", y="Probability"), range_y=[0, 1]))

# ----------------------------------------------------------------------------
# TAB 3: STORAGE MONITORING
# ----------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Storage condition indicators and alerts")
    st.caption("Each lot gets one point per risk flag: long storage (over the crop limit), high moisture (over the crop "
               "limit), open storage, no drying (rice/corn/coconut). Limits are editable in the sidebar. "
               "Alert: 0 = OK, 1 = Watch, 2 = High, 3+ = Critical.")
    flagged = dff[dff["alert_score"] >= 2]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lots flagged (High/Critical)", f"{len(flagged)}", f"{len(flagged) / len(dff) * 100:.0f}% of lots", delta_color="off")
    m2.metric("Critical lots", int((dff["alert_level"] == "Critical").sum()))
    m3.metric("Harvest in flagged lots", f"{flagged['harvest_volume_kg'].sum() / 1000:,.1f} t")
    m4.metric("Avg storage duration", f"{dff['storage_duration_days'].mean():.0f} days")

    a, b = st.columns(2)
    with a:
        ac = dff["alert_level"].value_counts().reindex(ALERT_ORDER).fillna(0).reset_index()
        ac.columns = ["alert_level", "lots"]
        show(px.bar(ac, x="alert_level", y="lots", color="alert_level", color_discrete_map=ALERT_COLORS,
                    title="Lots by alert level"))
    with b:
        reasons = pd.DataFrame({"risk flag": ["Long storage", "High moisture", "Open storage", "No drying"],
                                "lots": [int(dff["f_long"].sum()), int(dff["f_moist"].sum()),
                                         int(dff["f_open"].sum()), int(dff["f_nodry"].sum())]})
        show(px.bar(reasons, x="risk flag", y="lots", title="Which risk flags occur most"))

    st.markdown("**Indicators by storage type**")
    ind = (dff.groupby("storage_type").agg(lots=("barangay", "size"), avg_days=("storage_duration_days", "mean"),
                                           avg_moisture=("moisture_level_percent", "mean"),
                                           avg_loss_pct=("loss_percentage", "mean"),
                                           pct_flagged=("alert_score", lambda s: (s >= 2).mean() * 100))
           .round(1).reset_index().sort_values("avg_loss_pct", ascending=False))
    table(ind)

    st.markdown("**How long can a harvest be stored before loss becomes high?**")
    lim, curve = storage_limits(dff, float(high_cut))
    if lim.empty:
        st.info("Not enough records per crop in the current selection to estimate storage limits.")
    else:
        table(lim)
        show(px.line(curve, x="avg_days", y="avg_loss", color="crop_type", markers=True,
                     labels=dict(avg_days="Average storage days (per duration bin)", avg_loss="Average loss %"),
                     title="Average loss by storage-duration bin"))
        st.caption(f"'Reaches High' = the first duration bin whose average loss is at or above {high_cut:g}%. "
                   "This is an observed pattern, not a guaranteed safe limit. For fresh crops (banana, vegetables) average loss may "
                   "already be high after a few days - consider crop-specific loss cut-offs for them.")

    st.markdown("**Flagged records**")
    min_alert = st.selectbox("Show lots with alert level at least", ["Watch", "High", "Critical"], index=1)
    thr = {"Watch": 1, "High": 2, "Critical": 3}[min_alert]
    ftab = (dff[dff["alert_score"] >= thr]
            [["barangay", "season_year", "crop_type", "storage_type", "drying_method", "storage_duration_days",
              "moisture_level_percent", "harvest_volume_kg", "loss_percentage", "alert_level", "alert_reasons"]]
            .sort_values("loss_percentage", ascending=False).round(1))
    table(ftab)
    st.download_button("⬇ Download flagged records (CSV)", ftab.to_csv(index=False).encode(),
                       "flagged_storage_records.csv", "text/csv")

# ----------------------------------------------------------------------------
# TAB 4: INTERACTIVE VISUALIZATION
# ----------------------------------------------------------------------------
with tabs[3]:
    a, b = st.columns(2)
    with a:
        crop_rate = loss_rate(dff, "crop_type").rename("loss_rate_pct").reset_index()
        show(px.bar(crop_rate, x="crop_type", y="loss_rate_pct", color="crop_type", title="Loss rate by crop (%)"))
        show(px.box(dff, x="drying_method", y="loss_percentage", color="drying_method",
                    title="Loss % by drying method"))
    with b:
        st_rate = loss_rate(dff, "storage_type").rename("loss_rate_pct").reset_index()
        show(px.bar(st_rate, x="storage_type", y="loss_rate_pct", color="storage_type",
                    title="Loss rate by storage type (%)"))
        show(px.box(dff, x="handling_method", y="loss_percentage", color="handling_method",
                    title="Loss % by handling method"))

    show(px.scatter(dff, x="storage_duration_days", y="loss_percentage", color="crop_type", symbol="storage_type",
                    hover_data=["barangay", "season_year", "drying_method"],
                    title="Storage duration vs loss %"))
    show(px.scatter(dff, x="moisture_level_percent", y="loss_percentage", color="crop_type",
                    hover_data=["barangay", "storage_type"], title="Moisture vs loss %"))
    heat = dff.groupby(["crop_type", "storage_type"])["loss_percentage"].mean().round(1).reset_index()
    show(px.density_heatmap(heat, x="storage_type", y="crop_type", z="loss_percentage", histfunc="avg",
                            text_auto=True, color_continuous_scale="Reds", title="Average loss % by crop and storage"))

    st.subheader("Drill-down by barangay")
    sel = st.selectbox("Choose a barangay", sorted(dff["barangay"].unique()))
    d = dff[dff["barangay"] == sel]
    x1, x2, x3 = st.columns(3)
    with x1:
        show(px.pie(d, names="crop_type", values="harvest_volume_kg", title=f"{sel}: harvest by crop"))
    with x2:
        show(px.histogram(d, x="storage_type", color="loss_level", color_discrete_map=LOSS_COLORS,
                          title=f"{sel}: loss level by storage"))
    with x3:
        tr = loss_rate(d, "season_year").rename("loss_rate_pct").reset_index().sort_values("season_year")
        show(px.line(tr, x="season_year", y="loss_rate_pct", markers=True, title=f"{sel}: loss rate per season"))
    st.dataframe(d[REQUIRED + ["loss_percentage", "loss_level", "alert_level"]].round(1)
                 .sort_values("loss_percentage", ascending=False), hide_index=True)

# ----------------------------------------------------------------------------
# TAB 5: INTERPRETATION & INSIGHTS
# ----------------------------------------------------------------------------
insights = []
cr, sr, dr = (loss_rate(dff, c).sort_values(ascending=False) for c in ["crop_type", "storage_type", "drying_method"])
insights.append(f"Overall, {total_l / total_h * 100:.1f}% of harvested volume was lost ({total_l / 1000:,.1f} t of "
                f"{total_h / 1000:,.1f} t).")
insights.append(f"Highest-loss crop: {cr.index[0]} ({cr.iloc[0]:.1f}%); lowest: {cr.index[-1]} ({cr.iloc[-1]:.1f}%).")
if len(sr) > 1:
    insights.append(f"Storage matters: {sr.index[0]} loses {sr.iloc[0]:.1f}% versus {sr.iloc[-1]:.1f}% for {sr.index[-1]}.")
if len(dr) > 1:
    insights.append(f"Drying matters for grains/coconut-type crops: '{dr.index[0]}' has the highest loss rate "
                    f"({dr.iloc[0]:.1f}%), '{dr.index[-1]}' the lowest ({dr.iloc[-1]:.1f}%). "
                    "(Fresh crops record 'None' by nature, which affects this overall comparison.)")
topf = res["importance"][best["Model"]].iloc[0]
insights.append(f"{best['Model']} reached {best['Accuracy'] * 100:.1f}% accuracy; the most influential factor is "
                f"'{topf['feature']}' (importance {topf['importance']:.2f}).")
insights.append(f"K-Means found {km['best_k']} condition groups; the highest-loss group is {km['worst']} "
                f"(mostly {km['prof'].iloc[0]['top_crop'].lower()}, stored in {km['prof'].iloc[0]['top_storage'].lower()}).")
if not lim.empty:
    hit = lim[lim["average_loss_reaches_High_at"] != "not reached in observed range"]
    if len(hit):
        insights.append("Storage-duration pattern: " + "; ".join(
            f"{r.crop_type} reaches high average loss at {r.average_loss_reaches_High_at}" for r in hit.itertuples()) + ".")
insights.append(f"{len(flagged)} lots ({len(flagged) / len(dff) * 100:.0f}%) are flagged High/Critical for storage risk.")
insights.append(f"Highest-priority barangay: **{bprio.iloc[0]['barangay']}** "
                f"({bprio.iloc[0]['loss_rate_pct']:.1f}% loss rate).")

with tabs[4]:
    st.subheader("What the patterns mean (plain language)")
    for t in insights:
        st.markdown(f"- {t}")
    st.info("Insights are computed from the data currently loaded. With synthetic data they only demonstrate the method; "
            "re-read them after loading real records. Patterns show association, not proven cause.")
    with st.expander("How to read the model outputs"):
        st.markdown("- **Accuracy**: share of test lots given the correct loss level.\n"
                    "- **Precision / Recall / F1**: quality per class, averaged (weighted).\n"
                    "- **Confusion matrix**: rows = actual, columns = predicted.\n"
                    "- **Feature importance**: which inputs the model relied on most.\n"
                    "- **Decision Tree rules**: plain if/then paths to each predicted level.\n"
                    "- **Clusters**: groups of lots with similar harvest and storage conditions.")

# ----------------------------------------------------------------------------
# TAB 6: DECISION SUPPORT & REPORTING
# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Priority barangays")
    st.caption("Priority index (0-100) = 50% loss rate + 30% share of high-loss lots + 20% share of flagged storage lots. "
               "Relative to the selected data.")
    table(bprio[["rank", "barangay", "tier", "priority_index", "loss_rate_pct", "pct_high_loss", "pct_flagged",
                 "pct_open", "pct_no_drying", "lots"]].round(1))
    show(px.bar(bprio, x="barangay", y="priority_index", color="tier", title="Priority index by barangay"))

    st.subheader("Recommended storage and drying improvements")
    table(bprio[["rank", "barangay", "recommended_action"]])

    st.subheader("What-if: potential loss reduction")
    table(whatif)
    st.caption("Estimate = records using the risky practice, with their loss lowered to the average of the better practice "
               "for the same crop. It is based on association in the data, not a guarantee.")

    st.subheader("Download reports")
    summary = bprio[["rank", "barangay", "tier", "priority_index", "lots", "harvest_kg", "lost_kg", "loss_rate_pct",
                     "pct_high_loss", "pct_flagged", "recommended_action"]].round(2)
    lines = ["# Bunawan Post-Harvest Loss Report", "",
             f"Lots analysed: {len(dff)} (of {len(df)} cleaned records)",
             f"Total harvest: {total_h / 1000:,.1f} t | Total loss: {total_l / 1000:,.1f} t | "
             f"Loss rate: {total_l / total_h * 100:.1f}%",
             f"Loss levels: Low < {low_cut:g}%, Medium < {high_cut:g}%, High >= {high_cut:g}%",
             "", "## Model performance (80/20 split)", df_to_md(res["metrics"]),
             "", "## Key insights"] + [f"- {t.replace('**', '')}" for t in insights]
    lines += ["", f"## Clusters (k={km['best_k']})", df_to_md(km["prof"]),
              "", "## Priority barangays", df_to_md(summary[["rank", "barangay", "tier", "priority_index",
                                                              "loss_rate_pct", "pct_flagged"]]),
              "", "## Recommended actions"] + [f"- {r.barangay}: {r.recommended_action}" for r in summary.itertuples()]
    lines += ["", "## What-if improvements", df_to_md(whatif)]
    if upload is None:
        lines += ["", "NOTE: generated from SYNTHETIC demo data."]
    report_md = "\n".join(lines)

    a, b, c = st.columns(3)
    a.download_button("⬇ Barangay summary (CSV)", summary.to_csv(index=False).encode(),
                      "bunawan_postharvest_summary.csv", "text/csv")
    b.download_button("⬇ Filtered data (CSV)",
                      dff.drop(columns=["f_long", "f_moist", "f_open", "f_nodry"]).to_csv(index=False).encode(),
                      "bunawan_filtered_lots.csv", "text/csv")
    c.download_button("⬇ Full report (Markdown)", report_md.encode(), "bunawan_postharvest_report.md", "text/markdown")
    with st.expander("Preview report"):
        st.markdown(report_md)

# ----------------------------------------------------------------------------
# TAB 7: CAPSTONE DELIVERABLES
# ----------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Capstone deliverables checklist")
    table(pd.DataFrame({
        "Deliverable": ["Research title proposal", "Problem justification", "Dataset feasibility",
                        "Related literature", "Methodology", "System design",
                        "Expected decision-support outputs", "Research presentation"],
        "Where covered": ["Section 1 below", "Section 2 below", "Section 3 below + Tab 1",
                          "Section 4 below (fill in)", "Section 5 below + Tab 2",
                          "Section 6 below + whole dashboard", "Section 7 below + Tabs 5-6", "Section 8 below"]}))

    with st.expander("1. Research title proposal (three titles, domains, beneficiaries)", expanded=True):
        table(pd.DataFrame({
            "Proposed title": [
                "Data Mining-Based Analysis of Flood Vulnerability, Fertilizer Usage, and Rice Yield Prediction in Bunawan",
                "Development of a Data Mining-Based Farmer Profiling and Agricultural Assistance Analysis System in Bunawan, Agusan del Sur",
                "Development of a Data Mining-Based Agricultural Post-Harvest Loss Prediction and Storage Monitoring System in Bunawan, Agusan del Sur"],
            "Domain": ["Agriculture + disaster risk", "Agriculture / social services", "Agriculture / post-harvest"],
            "Beneficiaries": ["Municipal Agriculture Office, MDRRMO, rice farmers",
                              "Municipal Agriculture Office, farmers, farmers' associations, LGU",
                              "Farmers, cooperatives, Municipal Agriculture Office"]}))
        st.caption("This dashboard implements Title 3.")

    with st.expander("2. Problem justification"):
        st.markdown(
            "Farmers and the Municipal Agriculture Office keep records on harvest volume, drying, storage and losses, "
            "but these records are not analysed. Officers cannot easily see which crops, barangays or practices cause the "
            "highest post-harvest loss, or how long a harvest can be stored before loss becomes high. This study applies "
            "data mining and a monitoring dashboard to answer those questions and guide storage and drying improvements.")

    with st.expander("3. Dataset feasibility (source, sample records, attributes, access plan)"):
        st.markdown("**Planned sources:** MAO harvest and post-harvest records, cooperative storage/warehouse logs, "
                    "and farmer interviews or logbooks.")
        table(pd.DataFrame({"Attribute": REQUIRED,
                            "Type": ["Categorical", "Categorical/time", "Categorical", "Numeric (kg)", "Categorical",
                                     "Categorical", "Numeric (days)", "Categorical", "Numeric (%)", "Numeric (kg)"]}))
        st.markdown("**Sample records** (current data)")
        st.dataframe(raw[REQUIRED].head(5), hide_index=True)
        st.markdown(
            "**Access plan:** (1) request letter / data-sharing agreement with MAO and cooperatives; (2) request lot-level "
            "records **without names or contact details**; (3) comply with the Data Privacy Act and school ethics "
            "requirements; (4) agree on how loss and moisture were measured; (5) use the synthetic CSV only for testing "
            "until real data arrives.")

    with st.expander("4. Related literature (to complete)"):
        st.markdown(
            "Add 8-15 peer-reviewed or official sources (APA 7). Suggested search topics:\n"
            "- post-harvest losses of rice, corn, banana, coconut and vegetables in the Philippines (PHilMech, PhilRice, DA)\n"
            "- effects of drying method, moisture and storage type on grain quality and loss\n"
            "- machine learning (Decision Tree, Random Forest) for post-harvest loss prediction\n"
            "- storage monitoring systems and dashboards for agriculture\n\n"
            "Existing systems to compare: PHilMech post-harvest guidelines and tools, cooperative warehouse logbooks. "
            "Verify every citation yourself before submitting.")

    with st.expander("5. Methodology (data mining techniques and evaluation metrics)"):
        table(pd.DataFrame({
            "Step": ["Preprocessing", "Target creation", "Classification", "Clustering", "Monitoring", "Evaluation"],
            "Technique": ["Median/mode imputation; one-hot encoding; scaling for K-Means",
                          "loss_percentage = lost / harvested x 100; loss_level by cut-offs",
                          "Decision Tree (with rules) and Random Forest, 80/20 stratified split",
                          "K-Means on harvest and storage conditions; k via Elbow + Silhouette",
                          "Rule-based storage alerts (duration, moisture, open storage, no drying)",
                          "Accuracy, Precision, Recall, F1, confusion matrix, feature importance, silhouette score"]}))

    with st.expander("6. System design (wireframe, modules, architecture)"):
        st.graphviz_chart("""
        digraph G { rankdir=LR; node [shape=box, style=rounded];
          "MAO harvest records" -> "Anonymised CSV";
          "Cooperative storage logs" -> "Anonymised CSV";
          "Anonymised CSV" -> "Preprocessing";
          "Preprocessing" -> "Data mining (DT, RF, K-Means)";
          "Preprocessing" -> "Storage alert rules";
          "Data mining (DT, RF, K-Means)" -> "Streamlit + Plotly dashboard";
          "Storage alert rules" -> "Streamlit + Plotly dashboard";
          "Streamlit + Plotly dashboard" -> "Farmers, cooperatives, MAO"; }
        """)
        table(pd.DataFrame({
            "Module": ["Upload, settings & filters", "Data exploration", "Data mining analysis", "Storage monitoring",
                       "Interactive visualization", "Interpretation & insights", "Decision support & reporting"],
            "Purpose": ["Load CSV; loss cut-offs, alert limits, 6 filters", "Overview, stats, missing values",
                        "Models, rules, clusters, loss predictor", "Indicators, alerts, flagged records",
                        "Loss by crop, storage, drying; drill-down", "Plain-language findings",
                        "Priority barangays, actions, what-if, downloads"]}))
        st.code("""+--------------------------------------------------------------+
| SIDEBAR: upload | cut-offs | alert limits | 6 filters          |
+--------------------------------------------------------------+
| KPI: total harvest | total loss | loss rate % | accuracy       |
+--------------------------------------------------------------+
| TABS: Explore | Mining | Monitoring | Visualize | Insights |  |
|       Decide & Report | Deliverables                         |
+--------------------------------------------------------------+
| RECOMMENDATION PANEL (top barangays + actions)               |
+--------------------------------------------------------------+""", language="text")

    with st.expander("7. Expected decision-support outputs"):
        table(pd.DataFrame({
            "Decision / intervention / policy": ["Which barangays get storage/drying support first",
                                                 "Which storage practices to discourage (e.g., open storage)",
                                                 "Maximum recommended storage time per crop",
                                                 "Which lots to inspect or sell first (alerts)"],
            "Supported by": ["Priority index and clusters", "Loss by storage type + what-if estimates",
                             "Storage-duration pattern table", "Flagged records list"]}))

    with st.expander("8. Research presentation (oral defense)"):
        st.markdown(
            "**Suggested flow (10-12 min):** problem -> objectives -> dataset and privacy -> methodology -> live demo "
            "(KPIs, mining tab, monitoring tab, decision tab) -> insights -> limitations -> recommendations.\n\n"
            "**Likely panel questions:** How were loss-level cut-offs chosen? Why do alert limits differ by crop? How did "
            "you avoid leakage? How is moisture measured for fresh produce? How reliable are the what-if estimates? "
            "What are the limits of synthetic data?")

# ----------------------------------------------------------------------------
# RECOMMENDATION PANEL (bottom)
# ----------------------------------------------------------------------------
st.divider()
st.subheader("📌 Recommendation panel")
top = bprio.head(3)
cols = st.columns(len(top))
for col, (_, r) in zip(cols, top.iterrows()):
    with col:
        st.markdown(f"**#{int(r['rank'])} {r['barangay']}**  \n{r['tier']} - index {r['priority_index']:.0f}")
        st.write(r["recommended_action"])
