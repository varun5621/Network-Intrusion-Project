"""
Streamlit dashboard for the ML-based Network Intrusion Detection System (UNSW-NB15).

Run from the project folder:   streamlit run app.py

Scores uploaded UNSW-NB15 CSV or Parquet records with the saved binary and multiclass
pipelines and explains individual predictions with SHAP.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.metrics import confusion_matrix

import nids_utils as nu

st.set_page_config(page_title="Network intrusion detection", page_icon=":shield:", layout="wide")

ATTACK_TINT = "#F6D9D2"
MAX_UPLOAD_ROWS = 20000
ESSENTIAL_CONTEXT = ["proto", "service", "state", "dur", "sbytes", "dbytes"]


@st.cache_resource(show_spinner="Loading trained models...")
def load_assets():
    meta = nu.load_json(nu.META_PATH)
    bin_path = nu.MODEL_DIR / "nids_binary_pipeline.joblib"
    if not meta or not bin_path.exists() or "feature_columns" not in meta:
        return None
    mc_path = nu.MODEL_DIR / "nids_multiclass_pipeline.joblib"
    binary = joblib.load(bin_path)
    return {
        "meta": meta,
        "binary": binary,
        "multi": joblib.load(mc_path) if mc_path.exists() else None,
        "explainer": nu.get_tree_explainer(binary.named_steps["clf"]),
        "names": list(binary.named_steps["pre"].get_feature_names_out()),
    }


def read_uploaded_records(uploaded_file):
    """Read an uploaded CSV or Parquet file into a clean RangeIndex DataFrame."""
    name = uploaded_file.name.lower()
    if name.endswith((".parquet", ".pq")):
        df = pd.read_parquet(uploaded_file)
    elif name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        raise ValueError("Unsupported file format. Please upload a .csv or .parquet file.")
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Scoring records...")
def score_records(df, _assets):
    meta = _assets["meta"]
    X = nu.prepare_features(df, meta["feature_columns"])
    risk = _assets["binary"].predict_proba(X)[:, 1]
    category = None
    if _assets["multi"] is not None and meta.get("multiclass_classes"):
        category = np.array(meta["multiclass_classes"])[_assets["multi"].predict(X)]
    return X, risk, category


assets = load_assets()
st.title("Network intrusion detection")
st.caption("Upload UNSW-NB15 network flow records (CSV or Parquet) to detect attacks and inspect predictions.")

if assets is None:
    st.error("The trained model was not found. Run the project notebook "
             "(NIDS_Capstone2_Full_Project.ipynb) from top to bottom first - it creates the files in the "
             "`models` folder - then reload this page.")
    st.stop()
meta = assets["meta"]

with st.sidebar:
    st.header("Upload records")
    up = st.file_uploader("CSV or Parquet in UNSW-NB15 format", type=["csv", "parquet", "pq"])
    sample_path = nu.DATA_DIR / nu.SAMPLE_FILE
    use_sample = False
    if up is None and sample_path.exists():
        use_sample = st.checkbox("Use built-in sample data (1,500 records)", value=True)
        st.download_button(
            "Download sample CSV",
            sample_path.read_bytes(),
            nu.SAMPLE_FILE,
            "text/csv",
        )
    if up is None and not use_sample:
        st.info("Upload a `.csv` or `.parquet` file with UNSW-NB15 feature columns. "
                "A `label` column is optional; if present, detection accuracy metrics are shown.")
        st.stop()

    try:
        df = read_uploaded_records(up) if up is not None else pd.read_csv(sample_path).reset_index(drop=True)
    except Exception as err:
        src_name = up.name if up is not None else nu.SAMPLE_FILE
        st.error(f"Could not read `{src_name}`: {err}")
        st.stop()

    if up is None:
        st.caption("Showing built-in UNSW-NB15 sample (`data/sample_records.csv`).")

    if df.empty:
        st.warning("The uploaded file has 0 rows.")
        st.stop()

    if len(df) > MAX_UPLOAD_ROWS:
        st.warning(f"Only the first {MAX_UPLOAD_ROWS:,} of {len(df):,} rows are scored.")
        df = df.head(MAX_UPLOAD_ROWS).reset_index(drop=True)

    thr = float(meta.get("threshold", 0.5))
    st.caption(f"Alert threshold: {thr:.2f} (tuned default)")

try:
    X, risk, category = score_records(df, assets)
except ValueError as err:
    st.error(str(err))
    st.stop()

flag = risk >= thr
label_series = pd.to_numeric(df["label"], errors="coerce") if "label" in df.columns else None
has_truth = label_series is not None and label_series.notna().any()
if has_truth:
    y = label_series.fillna(0).astype(int).to_numpy()
    actual = (df["attack_cat"].astype(str).str.strip().replace({"Backdoors": "Backdoor"}).to_numpy()
              if "attack_cat" in df.columns else np.where(y == 1, "Attack", "Normal"))

res = pd.DataFrame({
    "verdict": np.where(flag, "Attack", "Benign"),
    "risk": risk,
})
if category is not None:
    res["attack_type"] = np.where(flag, category, "-")
if has_truth:
    res.insert(0, "actual", actual)
    res["outcome"] = np.select([(y == 1) & flag, (y == 0) & flag, (y == 1) & ~flag],
                               ["Caught attack", "False alarm", "Missed attack"], "Correct benign")
for col in ESSENTIAL_CONTEXT:
    if col in df.columns:
        res[col] = df[col].to_numpy()

k = st.columns(4)
k[0].metric("Records scored", f"{len(res):,}")
k[1].metric("Flagged as attack", f"{int(flag.sum()):,}", f"{flag.mean():.1%} of records", delta_color="off")
k[2].metric("Highest risk", f"{risk.max():.2f}")
if has_truth:
    tn, fp, fn, tp = confusion_matrix(y, flag.astype(int), labels=[0, 1]).ravel()
    k[3].metric("Attacks caught", f"{tp / (tp + fn):.1%}" if (tp + fn) else "n/a",
                f"false alarms: {fp / (fp + tn):.1%} of benign" if (fp + tn) else None, delta_color="off")
else:
    k[3].metric("Mean risk", f"{risk.mean():.2f}")

tab_pred, tab_explain = st.tabs(["Predictions", "Explain a record"])

with tab_pred:
    left, right = st.columns([3, 1])
    with right:
        st.markdown("**Flagged attack types**")
        if flag.any() and category is not None:
            st.bar_chart(pd.Series(category[flag]).value_counts())
        else:
            st.write("No records flagged at this threshold.")
    with left:
        view = st.radio("Show", ["All records", "Flagged only"], horizontal=True)
        shown = res[flag] if view == "Flagged only" else res
        shown = shown.sort_values("risk", ascending=False)
        styled = shown.style.apply(
            lambda r: [f"background-color: {ATTACK_TINT}" if r["verdict"] == "Attack" else "" for _ in r], axis=1
        ).format({"risk": "{:.3f}"})
        st.dataframe(styled, height=430)
        st.download_button("Download predictions (CSV)", res.to_csv(index=False).encode("utf-8"),
                           "nids_predictions.csv", "text/csv")

with tab_explain:
    st.write("Pick a record to see which features pushed its risk score toward *attack* or *benign*.")
    order = np.argsort(-risk).tolist()
    pos = st.selectbox(
        "Record", order,
        format_func=lambda i: f"Row {i}: {res['verdict'].iloc[i]}, risk {risk[i]:.2f}"
                              + (f", actual {actual[i]}" if has_truth else ""))
    Xt = assets["binary"].named_steps["pre"].transform(X.iloc[[pos]])
    expl = nu.shap_explanation(assets["explainer"], Xt, assets["names"])

    plt.close("all")
    shap.plots.waterfall(expl[0], max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Input feature values for this record"):
        st.dataframe(X.iloc[[pos]].T.rename(columns={X.index[pos]: "value"}).astype(str))
