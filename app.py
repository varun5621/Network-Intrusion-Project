"""
Streamlit dashboard for the ML-based Network Intrusion Detection System (UNSW-NB15).

Run from the project folder:   streamlit run app.py
"""
import hashlib
from pathlib import Path

import altair as alt
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

import nids_utils as nu

st.set_page_config(
    page_title="NIDS Threat Intelligence Dashboard",
    page_icon=":shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_UPLOAD_ROWS = 20000
DEFAULT_PAGE_SIZE = 100

MODEL_FILES = {
    "Random Forest": "nids_binary_pipeline.joblib",
    "LightGBM": "binary_lightgbm.joblib",
    "XGBoost": "binary_xgboost.joblib",
    "Decision Tree": "binary_decision_tree.joblib",
    "Logistic Regression": "binary_logistic_regression.joblib",
    "Linear SVM": "binary_linear_svm.joblib",
}

ATTACK_DESCRIPTIONS = {
    "Generic": "Attacks against block ciphers / standard cryptographic or protocol implementations.",
    "Exploits": "Active exploitation of known software, OS, or service vulnerabilities.",
    "Fuzzers": "Automated malformed or random inputs sent to crash or probe applications.",
    "DoS": "Denial-of-Service traffic flooding aimed at exhausting host or network resources.",
    "Reconnaissance": "Port scanning, service enumeration, and target information gathering.",
    "Analysis": "Port/spam/HTML script probing looking for network weaknesses.",
    "Backdoor": "Stealthy access channels bypassing normal authentication.",
    "Shellcode": "Small executable payload code injected to take control of a target process.",
    "Worms": "Self-replicating malicious traffic spreading across hosts.",
    "Normal": "Legitimate baseline network traffic.",
}

FEATURE_INFO = {
    "ackdat": ("TCP ACK-DATA Delay", "Time between SYN-ACK and ACK packets in TCP handshake (s)."),
    "tcprtt": ("TCP Round-Trip Time", "Total TCP connection setup round-trip time (synack + ackdat)."),
    "synack": ("TCP SYN-ACK Delay", "Time between SYN and SYN-ACK packets during connection setup (s)."),
    "dload": ("Destination Bitrate", "Destination bits per second received in the flow."),
    "sload": ("Source Bitrate", "Source bits per second transmitted in the flow."),
    "bytes_ratio": ("Src/Dst Byte Ratio", "Ratio of source bytes to destination bytes ((sbytes+1)/(dbytes+1))."),
    "pkts_ratio": ("Src/Dst Packet Ratio", "Ratio of source packets to destination packets."),
    "total_bytes": ("Total Flow Bytes", "Combined source + destination byte volume."),
    "total_pkts": ("Total Packets", "Combined source + destination packet count."),
    "loss_ratio": ("Packet Loss Ratio", "Fraction of packets lost or retransmitted across the flow."),
    "dmean": ("Mean Dst Packet Size", "Average packet payload size sent by destination (bytes)."),
    "smean": ("Mean Src Packet Size", "Average packet payload size sent by source (bytes)."),
    "rate": ("Packet Rate", "Total packets per second over the flow duration."),
    "sbytes": ("Source Bytes", "Total bytes sent from source to destination."),
    "dbytes": ("Destination Bytes", "Total bytes sent from destination to source."),
    "spkts": ("Source Packets", "Number of packets sent from source to destination."),
    "dpkts": ("Destination Packets", "Number of packets sent from destination to source."),
    "dinpkt": ("Dst Inter-Packet Time", "Average interval between destination packets (ms)."),
    "sinpkt": ("Src Inter-Packet Time", "Average interval between source packets (ms)."),
    "dur": ("Flow Duration", "Total duration of the network connection (seconds)."),
    "swin": ("Src TCP Window", "Source TCP window advertisement size."),
    "dwin": ("Dst TCP Window", "Destination TCP window advertisement size."),
    "stcpb": ("Src TCP Base Seq", "Source TCP initial sequence number."),
    "dtcpb": ("Dst TCP Base Seq", "Destination TCP initial sequence number."),
    "sloss": ("Src Packet Loss", "Source packets retransmitted or dropped."),
    "dloss": ("Dst Packet Loss", "Destination packets retransmitted or dropped."),
    "sjit": ("Src Jitter", "Source packet arrival timing jitter (ms)."),
    "djit": ("Dst Jitter", "Destination packet arrival timing jitter (ms)."),
    "trans_depth": ("HTTP Pipeline Depth", "Pipelined HTTP request/response depth."),
    "response_body_len": ("HTTP Body Length", "Uncompressed content size transferred from HTTP server."),
    "ct_src_dport_ltm": ("Src→DstPort Connections", "Recent connections from same source IP to same destination port."),
    "ct_dst_sport_ltm": ("Dst→SrcPort Connections", "Recent connections to same destination IP from same source port."),
    "ct_flw_http_mthd": ("HTTP Method Flows", "Number of recent flows using HTTP methods (GET/POST)."),
    "ct_ftp_cmd": ("FTP Command Count", "Number of commands issued in an FTP session."),
    "is_ftp_login": ("FTP Authenticated", "Whether the FTP session used user/password login (1=Yes)."),
    "is_sm_ips_ports": ("Same Src/Dst IP & Port", "Flag indicating identical source and destination IP/port (land-attack signal)."),
}


def humanize_feature(raw_name):
    """Map raw or one-hot feature names to readable labels and descriptions."""
    if raw_name in FEATURE_INFO:
        label, desc = FEATURE_INFO[raw_name]
        return f"{label} ({raw_name})", desc
    if raw_name.startswith("proto_"):
        val = raw_name.replace("proto_", "")
        return f"Protocol = {val}", f"Transport/network protocol indicator ({val})."
    if raw_name.startswith("service_"):
        val = raw_name.replace("service_", "")
        val_disp = "none/unclassified (-)" if val == "-" else val
        return f"Service = {val_disp}", f"Application service indicator ({val_disp})."
    if raw_name.startswith("state_"):
        val = raw_name.replace("state_", "")
        return f"TCP/Flow State = {val}", f"Connection state flag ({val})."
    return raw_name, "Network flow attribute."


def severity_bucket(risk_arr):
    """Assign actionable SOC severity tiers from probability scores."""
    return np.select(
        [risk_arr >= 0.85, risk_arr >= 0.67, risk_arr >= 0.40],
        ["Critical", "High", "Medium"],
        default="Low",
    )


@st.cache_resource(show_spinner="Loading model metadata...")
def load_metadata():
    meta = nu.load_json(nu.META_PATH)
    if not meta or "feature_columns" not in meta:
        return None
    if not (nu.MODEL_DIR / MODEL_FILES["Random Forest"]).exists():
        return None
    return meta


@st.cache_resource(show_spinner="Loading detection model...")
def load_binary_model(model_name):
    path = nu.MODEL_DIR / MODEL_FILES[model_name]
    return joblib.load(path)


@st.cache_resource(show_spinner="Loading attack classifier...")
def load_multiclass_model():
    mc_path = nu.MODEL_DIR / "nids_multiclass_pipeline.joblib"
    return joblib.load(mc_path) if mc_path.exists() else None


@st.cache_resource(show_spinner="Initializing SHAP explainer...")
def load_explainer(model_name):
    pipe = load_binary_model(model_name)
    clf = pipe.named_steps["clf"]
    if model_name in nu.TREE_MODELS:
        return "tree", nu.get_tree_explainer(clf)
    return "linear", clf


@st.cache_data
def load_sample_bytes():
    path = nu.DATA_DIR / nu.SAMPLE_FILE
    return path.read_bytes() if path.exists() else b""


@st.cache_data(show_spinner="Loading network records...")
def load_records(source_mode, file_bytes, file_name):
    if source_mode == "Built-in Sample (1,500 flows)":
        df = pd.read_csv(nu.DATA_DIR / nu.SAMPLE_FILE)
    elif source_mode == "UNSW-NB15 Test Set (20,000-flow sample)":
        df = pd.read_parquet(nu.DATA_DIR / "UNSW_NB15_testing-set.parquet").sample(
            n=MAX_UPLOAD_ROWS, random_state=nu.RANDOM_STATE
        )
    else:
        import io
        buf = io.BytesIO(file_bytes)
        if file_name.lower().endswith((".parquet", ".pq")):
            df = pd.read_parquet(buf)
        elif file_name.lower().endswith(".csv"):
            df = pd.read_csv(buf)
        else:
            raise ValueError("Unsupported file format. Please upload a .csv or .parquet file.")
    df = df.reset_index(drop=True)
    truncated = False
    original_rows = len(df)
    if len(df) > MAX_UPLOAD_ROWS:
        df = df.head(MAX_UPLOAD_ROWS).reset_index(drop=True)
        truncated = True
    return df, truncated, original_rows


@st.cache_data(show_spinner="Scoring flows with ML pipeline...")
def score_records(source_key, model_name, _df, feature_columns, multiclass_classes):
    binary = load_binary_model(model_name)
    multi = load_multiclass_model()
    X = nu.prepare_features(_df, list(feature_columns))
    risk = binary.predict_proba(X)[:, 1]
    category = None
    if multi is not None and multiclass_classes:
        category = np.array(list(multiclass_classes))[multi.predict(X)]

    has_truth = False
    y = None
    actual = None
    if "label" in _df.columns:
        label_series = pd.to_numeric(_df["label"], errors="coerce")
        if label_series.notna().any():
            has_truth = True
            y = label_series.fillna(0).astype(int).to_numpy()
            if "attack_cat" in _df.columns:
                actual = (
                    _df["attack_cat"].astype(str).str.strip().replace({"Backdoors": "Backdoor"}).to_numpy()
                )
            else:
                actual = np.where(y == 1, "Attack", "Normal")

    # Compute benign medians once for plain-English anomaly comparison in Explainer
    ref_cols = [c for c in ["dur", "sbytes", "dbytes", "spkts", "dpkts", "rate", "tcprtt", "smean", "dmean"] if c in X.columns]
    if has_truth and (y == 0).any():
        benign_medians = X.loc[y == 0, ref_cols].median(numeric_only=True).to_dict()
    else:
        benign_medians = X.loc[risk < 0.5, ref_cols].median(numeric_only=True).to_dict()
        if not benign_medians:
            benign_medians = X[ref_cols].median(numeric_only=True).to_dict()

    return {
        "X": X,
        "risk": risk,
        "category": category,
        "has_truth": has_truth,
        "y": y,
        "actual": actual,
        "benign_medians": benign_medians,
    }


@st.cache_data
def explain_single_row(source_key, model_name, row_pos, _X_row):
    """Compute feature contributions for one row (cached per row & model)."""
    pipe = load_binary_model(model_name)
    pre = pipe.named_steps["pre"]
    names = list(pre.get_feature_names_out())
    Xt = np.asarray(pre.transform(_X_row))
    kind, obj = load_explainer(model_name)

    if kind == "tree":
        expl = nu.shap_explanation(obj, Xt, names)
        vals = np.asarray(expl[0].values, dtype=float)
        base_val = float(expl[0].base_values)
        return vals, base_val, names, Xt[0], expl

    # Linear models: LogisticRegression or CalibratedClassifierCV(LinearSVC)
    if hasattr(obj, "coef_"):
        coef = obj.coef_[0]
    else:
        coef = np.mean([c.estimator.coef_[0] for c in obj.calibrated_classifiers_], axis=0)
    vals = coef * Xt[0]
    return vals, 0.0, names, Xt[0], None


@st.cache_data
def load_benchmark_tables():
    tables = {}
    for name in [
        "binary_results",
        "multiclass_results",
        "multiclass_per_class",
        "false_positive_comparison",
        "heldout_attack_category",
        "shap_global_importance",
    ]:
        p = nu.TAB_DIR / f"{name}.csv"
        if p.exists():
            tables[name] = pd.read_csv(p)
    return tables


def build_base_frame(df, scored, threshold):
    """Assemble lightweight display DataFrame for the current threshold (no heavy Styler)."""
    risk = scored["risk"]
    flag = risk >= threshold
    category = scored["category"]
    has_truth = scored["has_truth"]
    y = scored["y"]
    actual = scored["actual"]

    data = {
        "row_id": np.arange(len(risk)),
        "severity": severity_bucket(risk),
        "verdict": np.where(flag, "Attack", "Benign"),
        "risk": np.round(risk, 4),
        "attack_type": np.where(flag, category, "Benign") if category is not None else np.where(flag, "Attack", "Benign"),
    }
    if has_truth:
        data["actual"] = actual
        data["outcome"] = np.select(
            [(y == 1) & flag, (y == 0) & flag, (y == 1) & ~flag],
            ["Caught attack", "False alarm", "Missed attack"],
            default="Correct benign",
        )
    for col in ["proto", "service", "state", "dur", "sbytes", "dbytes", "rate"]:
        if col in df.columns:
            data[col] = df[col].to_numpy()
    return pd.DataFrame(data), flag


def build_plain_english_summary(row_pos, res_row, X_row, vals, names, benign_medians):
    """Turn raw SHAP/linear drivers into readable security takeaways."""
    order = np.argsort(-np.abs(vals))
    top_push_attack = []
    top_push_benign = []
    for idx in order:
        v = vals[idx]
        if abs(v) < 1e-4:
            continue
        raw_name = names[idx]
        label, _ = humanize_feature(raw_name)
        val_str = f"{X_row[raw_name].iloc[0]:.4g}" if raw_name in X_row.columns else ""
        phrase = f"**{label}**" + (f" (`{val_str}`)" if val_str else "")
        if v > 0 and len(top_push_attack) < 3:
            top_push_attack.append(phrase)
        elif v < 0 and len(top_push_benign) < 2:
            top_push_benign.append(phrase)
        if len(top_push_attack) >= 3 and len(top_push_benign) >= 2:
            break

    verdict = res_row["verdict"]
    risk_pct = res_row["risk"] * 100
    atype = res_row["attack_type"]
    lines = []
    if verdict == "Attack":
        lines.append(
            f"**Row {row_pos}** is flagged as **{atype}** with **{risk_pct:.1f}% risk ({res_row['severity']})**."
        )
        if top_push_attack:
            lines.append("Primary threat signals pushing the score up: " + ", ".join(top_push_attack) + ".")
        if top_push_benign:
            lines.append("Mitigating normal-like signals: " + ", ".join(top_push_benign) + ".")
    else:
        lines.append(f"**Row {row_pos}** is classified as **Benign** (**{risk_pct:.1f}% risk**).")
        if top_push_benign:
            lines.append("Signals supporting normal traffic: " + ", ".join(top_push_benign) + ".")
        if top_push_attack:
            lines.append("Minor elevated signals observed: " + ", ".join(top_push_attack) + ".")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Load metadata & sidebar controls
# ---------------------------------------------------------------------------
meta = load_metadata()
st.title("Network Intrusion Detection & Threat Dashboard")
st.caption("UNSW-NB15 Real-Time Flow Scoring, Attack Classification, Alert Triage & Explainable AI")

if meta is None:
    st.error(
        "Trained models were not found in `models/`. Run `NIDS_Capstone2_Full_Project.ipynb` first, then reload."
    )
    st.stop()

default_thr = float(meta.get("threshold", 0.67))
sample_bytes = load_sample_bytes()
has_full_test = (nu.DATA_DIR / "UNSW_NB15_testing-set.parquet").exists()

with st.sidebar:
    st.header("1. Traffic Source")
    source_options = []
    if (nu.DATA_DIR / nu.SAMPLE_FILE).exists():
        source_options.append("Built-in Sample (1,500 flows)")
    if has_full_test:
        source_options.append("UNSW-NB15 Test Set (20,000-flow sample)")
    source_options.append("Upload CSV / Parquet")

    source_mode = st.radio("Dataset", source_options, index=0)
    uploaded = None
    if source_mode == "Upload CSV / Parquet":
        uploaded = st.file_uploader("Upload UNSW-NB15 file", type=["csv", "parquet", "pq"])
        if uploaded is None:
            st.info("Upload a `.csv` or `.parquet` file with UNSW-NB15 columns (or switch to Built-in Sample).")
            if sample_bytes:
                st.download_button("Download sample CSV", sample_bytes, nu.SAMPLE_FILE, "text/csv")
            st.stop()

    if sample_bytes and source_mode != "Upload CSV / Parquet":
        st.download_button("Download sample CSV", sample_bytes, nu.SAMPLE_FILE, "text/csv", width="stretch")

    st.divider()
    st.header("2. Detection Settings")
    available_models = [m for m, fname in MODEL_FILES.items() if (nu.MODEL_DIR / fname).exists()]
    model_name = st.selectbox(
        "Binary Detection Model",
        available_models,
        index=0,
        help="Random Forest is the tuned primary model (97.9% ROC-AUC). LightGBM and XGBoost are also available.",
    )

    if "threshold" not in st.session_state:
        st.session_state["threshold"] = round(default_thr, 2)

    preset_cols = st.columns(3)
    if preset_cols[0].button("Sensitive\n(0.50)", width="stretch"):
        st.session_state["threshold"] = 0.50
    if preset_cols[1].button("Balanced\n(0.67)", width="stretch"):
        st.session_state["threshold"] = round(default_thr, 2)
    if preset_cols[2].button("Strict\n(0.85)", width="stretch"):
        st.session_state["threshold"] = 0.85

    thr = st.slider(
        "Alert Threshold",
        min_value=0.10,
        max_value=0.95,
        step=0.01,
        key="threshold",
        help="Lower threshold catches more attacks (higher recall) at the cost of more false alarms.",
    )

# ---------------------------------------------------------------------------
# Load & score dataset (cached — threshold changes do NOT re-run ML scoring)
# ---------------------------------------------------------------------------
try:
    if uploaded is not None:
        fbytes = uploaded.getvalue()
        source_key = f"upload:{uploaded.name}:{hashlib.md5(fbytes).hexdigest()[:12]}"
        df_raw, was_truncated, orig_rows = load_records(source_mode, fbytes, uploaded.name)
    else:
        source_key = source_mode
        df_raw, was_truncated, orig_rows = load_records(source_mode, b"", "")
except Exception as err:
    st.error(f"Could not load records: {err}")
    st.stop()

if df_raw.empty:
    st.warning("The selected dataset has 0 rows.")
    st.stop()

if was_truncated:
    st.info(f"Loaded first {MAX_UPLOAD_ROWS:,} of {orig_rows:,} rows to keep dashboard responsiveness fast.")

try:
    scored = score_records(
        source_key,
        model_name,
        df_raw,
        tuple(meta["feature_columns"]),
        tuple(meta.get("multiclass_classes", [])),
    )
except ValueError as err:
    st.error(str(err))
    st.stop()

res_df, flag = build_base_frame(df_raw, scored, thr)
has_truth = scored["has_truth"]
risk = scored["risk"]
n_total = len(res_df)
n_flagged = int(flag.sum())
n_critical = int((risk >= 0.85).sum())

# ---------------------------------------------------------------------------
# Executive Threat Posture & KPIs
# ---------------------------------------------------------------------------
flagged_types = res_df.loc[flag, "attack_type"].value_counts()
top_attack_str = ", ".join(f"{k} ({v:,})" for k, v in flagged_types.head(3).items()) if n_flagged else "None"
if n_flagged / n_total >= 0.35:
    st.warning(
        f"**Elevated Threat Activity:** {n_flagged:,} of {n_total:,} flows ({n_flagged / n_total:.1%}) "
        f"flagged at threshold **{thr:.2f}** using **{model_name}**. Top detected threats: {top_attack_str}.",
        icon="🚨",
    )
elif n_flagged > 0:
    st.warning(
        f"**Moderate Alerts:** {n_flagged:,} of {n_total:,} flows ({n_flagged / n_total:.1%}) "
        f"flagged at threshold **{thr:.2f}** using **{model_name}**. Top detected threats: {top_attack_str}.",
        icon="⚠️",
    )
else:
    st.success(f"**All Clear:** No flows exceeded the {thr:.2f} risk threshold.", icon="✅")

k = st.columns(5)
k[0].metric("Flows Analyzed", f"{n_total:,}", help="Total network flows scored in this view.", border=True)
k[1].metric(
    "Threats Flagged",
    f"{n_flagged:,}",
    f"{n_flagged / n_total:.1%} of traffic",
    delta_color="off",
    border=True,
)
k[2].metric(
    "Critical Alerts (>=85%)",
    f"{n_critical:,}",
    f"{n_critical / n_total:.1%} highest priority",
    delta_color="off",
    border=True,
)
if has_truth:
    y = scored["y"]
    tn, fp, fn, tp = confusion_matrix(y, flag.astype(int), labels=[0, 1]).ravel()
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    k[3].metric("Attacks Caught (Recall)", f"{rec:.1%}", f"{tp:,} caught / {fn:,} missed", delta_color="off", border=True)
    k[4].metric("False Alarm Rate (FPR)", f"{fpr:.1%}", f"{fp:,} false alarms", delta_color="off", border=True)
else:
    k[3].metric("Mean Risk Score", f"{risk.mean():.2f}", border=True)
    k[4].metric("Peak Risk Score", f"{risk.max():.2f}", border=True)

# ---------------------------------------------------------------------------
# Tabs with @st.fragment isolation for zero-lag interaction
# ---------------------------------------------------------------------------
tab_overview, tab_triage, tab_explain, tab_sim, tab_bench = st.tabs(
    [
        "Threat Overview",
        "Alert Triage",
        "Explain a Prediction",
        "Live Flow Simulator",
        "Model Benchmarks",
    ]
)


@st.fragment
def render_overview_tab():
    c1, c2 = st.columns([1.2, 1])

    with c1:
        st.subheader("Detected Attack Categories")
        if n_flagged > 0:
            cat_summary = (
                res_df.loc[flag]
                .groupby("attack_type", as_index=False)
                .agg(flows=("row_id", "count"), avg_risk=("risk", "mean"), max_risk=("risk", "max"))
                .sort_values("flows", ascending=False)
            )
            cat_summary["share"] = cat_summary["flows"] / n_flagged
            cat_summary["meaning"] = cat_summary["attack_type"].map(lambda x: ATTACK_DESCRIPTIONS.get(x, ""))
            chart = (
                alt.Chart(cat_summary)
                .mark_bar(cornerRadiusEnd=4, color="#C8553D")
                .encode(
                    x=alt.X("flows:Q", title="Flagged Flows"),
                    y=alt.Y("attack_type:N", sort="-x", title="Predicted Category"),
                    tooltip=[
                        alt.Tooltip("attack_type:N", title="Category"),
                        alt.Tooltip("flows:Q", title="Flagged Flows", format=","),
                        alt.Tooltip("share:Q", title="Share of Threats", format=".1%"),
                        alt.Tooltip("avg_risk:Q", title="Avg Risk", format=".2f"),
                        alt.Tooltip("meaning:N", title="Description"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(chart, width="stretch")
            st.dataframe(
                cat_summary[["attack_type", "flows", "share", "avg_risk", "meaning"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "attack_type": "Category",
                    "flows": st.column_config.NumberColumn("Flows", format="%d"),
                    "share": st.column_config.ProgressColumn("Share", min_value=0, max_value=1, format="%.1f%%"),
                    "avg_risk": st.column_config.NumberColumn("Avg Risk", format="%.2f"),
                    "meaning": "What It Means",
                },
            )
        else:
            st.info("No threats flagged at the current threshold.")

    with c2:
        st.subheader("Risk Score Distribution")
        # Pre-bin in NumPy so Vega-Lite renders 20 bars instead of 20k raw points
        bins = np.linspace(0.0, 1.0, 21)
        labels = [f"{bins[i]:.2f}-{bins[i+1]:.2f}" for i in range(20)]
        bin_idx = np.clip(np.digitize(risk, bins, right=False) - 1, 0, 19)
        if has_truth:
            hist_df = pd.DataFrame({
                "bin_mid": (bins[bin_idx] + bins[bin_idx + 1]) / 2,
                "bin_range": [labels[i] for i in bin_idx],
                "group": np.where(scored["y"] == 1, "Actual Attack", "Actual Benign"),
            }).groupby(["bin_mid", "bin_range", "group"], as_index=False).size()
            color_scale = alt.Scale(domain=["Actual Benign", "Actual Attack"], range=["#1F7A8C", "#C8553D"])
        else:
            hist_df = pd.DataFrame({
                "bin_mid": (bins[bin_idx] + bins[bin_idx + 1]) / 2,
                "bin_range": [labels[i] for i in bin_idx],
                "group": np.where(flag, "Flagged Attack", "Benign"),
            }).groupby(["bin_mid", "bin_range", "group"], as_index=False).size()
            color_scale = alt.Scale(domain=["Benign", "Flagged Attack"], range=["#1F7A8C", "#C8553D"])

        hist_chart = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.82)
            .encode(
                x=alt.X("bin_mid:Q", title="Predicted Risk Score", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("size:Q", title="Flow Count", stack=None),
                color=alt.Color("group:N", scale=color_scale, title=""),
                tooltip=[
                    alt.Tooltip("bin_range:N", title="Risk Range"),
                    alt.Tooltip("group:N", title="Class"),
                    alt.Tooltip("size:Q", title="Flows", format=","),
                ],
            )
            .properties(height=280)
        )
        thr_rule = alt.Chart(pd.DataFrame({"thr": [thr]})).mark_rule(color="#1B2A36", strokeDash=[5, 4], size=2).encode(x="thr:Q")
        st.altair_chart(hist_chart + thr_rule, width="stretch")

        if has_truth:
            st.subheader("Live Detection Accuracy (Labeled Data)")
            y_true = scored["y"]
            y_pred = flag.astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.1%}")
            m2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.1%}")
            m3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.1%}")
            m4.metric("F1 Score", f"{f1_score(y_true, y_pred, zero_division=0):.1%}")
            cm_df = pd.DataFrame(
                {
                    "Outcome": ["Caught Attacks (TP)", "Correct Benign (TN)", "False Alarms (FP)", "Missed Attacks (FN)"],
                    "Count": [int(tp), int(tn), int(fp), int(fn)],
                    "Meaning": [
                        "Attacks correctly blocked/alerted",
                        "Normal traffic allowed cleanly",
                        "Normal traffic wrongly flagged",
                        "Attacks that slipped below threshold",
                    ],
                }
            )
            st.dataframe(cm_df, hide_index=True, width="stretch")

    st.divider()
    st.subheader("Where Attacks Are Concentrating (Services & Protocols)")
    s1, s2 = st.columns(2)
    if "service" in res_df.columns:
        with s1:
            svc_df = (
                res_df.assign(is_attack=flag.astype(int))
                .groupby("service", as_index=False)
                .agg(total=("row_id", "count"), flagged=("is_attack", "sum"))
            )
            svc_df["attack_rate"] = svc_df["flagged"] / svc_df["total"]
            svc_df["service_label"] = svc_df["service"].replace({"-": "unclassified (-)"})
            svc_df = svc_df.sort_values("total", ascending=False).head(10)
            svc_chart = (
                alt.Chart(svc_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("flagged:Q", title="Flagged Flows"),
                    y=alt.Y("service_label:N", sort="-x", title="Top Services"),
                    color=alt.Color("attack_rate:Q", scale=alt.Scale(scheme="orangered"), title="Attack Rate"),
                    tooltip=[
                        alt.Tooltip("service_label:N", title="Service"),
                        alt.Tooltip("total:Q", title="Total Flows", format=","),
                        alt.Tooltip("flagged:Q", title="Flagged", format=","),
                        alt.Tooltip("attack_rate:Q", title="Attack Rate", format=".1%"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(svc_chart, width="stretch")

    if "proto" in res_df.columns:
        with s2:
            proto_df = (
                res_df.assign(is_attack=flag.astype(int))
                .groupby("proto", as_index=False)
                .agg(total=("row_id", "count"), flagged=("is_attack", "sum"))
            )
            proto_df["attack_rate"] = proto_df["flagged"] / proto_df["total"]
            proto_df = proto_df.sort_values("total", ascending=False).head(10)
            proto_chart = (
                alt.Chart(proto_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("flagged:Q", title="Flagged Flows"),
                    y=alt.Y("proto:N", sort="-x", title="Top Protocols"),
                    color=alt.Color("attack_rate:Q", scale=alt.Scale(scheme="tealblues"), title="Attack Rate"),
                    tooltip=[
                        alt.Tooltip("proto:N", title="Protocol"),
                        alt.Tooltip("total:Q", title="Total Flows", format=","),
                        alt.Tooltip("flagged:Q", title="Flagged", format=","),
                        alt.Tooltip("attack_rate:Q", title="Attack Rate", format=".1%"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(proto_chart, width="stretch")


@st.fragment
def render_triage_tab():
    st.subheader("Interactive Alert Triage")
    st.caption("Filter, prioritize, and export suspicious flows without lag.")

    fcols = st.columns([1.4, 1.2, 1.1, 1.1, 1.2])
    view_choices = ["Flagged attacks only", "Critical (>=0.85)", "All flows"]
    if has_truth:
        view_choices += ["False alarms", "Missed attacks"]

    view_opt = fcols[0].selectbox("Queue Filter", view_choices, index=0)
    attack_opts = sorted(res_df["attack_type"].unique().tolist())
    sel_types = fcols[1].multiselect("Attack Category", attack_opts, default=[], placeholder="All categories")
    proto_opts = sorted(res_df["proto"].unique().tolist()) if "proto" in res_df.columns else []
    sel_protos = fcols[2].multiselect("Protocol", proto_opts, default=[], placeholder="All protocols")
    svc_opts = sorted(res_df["service"].unique().tolist()) if "service" in res_df.columns else []
    sel_svcs = fcols[3].multiselect("Service", svc_opts, default=[], placeholder="All services")
    min_risk = fcols[4].slider("Min Risk", 0.0, 1.0, 0.0, 0.05)

    mask = np.ones(len(res_df), dtype=bool)
    if view_opt == "Flagged attacks only":
        mask &= flag
    elif view_opt == "Critical (>=0.85)":
        mask &= risk >= 0.85
    elif view_opt == "False alarms" and has_truth:
        mask &= res_df["outcome"].to_numpy() == "False alarm"
    elif view_opt == "Missed attacks" and has_truth:
        mask &= res_df["outcome"].to_numpy() == "Missed attack"

    if sel_types:
        mask &= res_df["attack_type"].isin(sel_types).to_numpy()
    if sel_protos and "proto" in res_df.columns:
        mask &= res_df["proto"].isin(sel_protos).to_numpy()
    if sel_svcs and "service" in res_df.columns:
        mask &= res_df["service"].isin(sel_svcs).to_numpy()
    if min_risk > 0:
        mask &= risk >= min_risk

    filtered = res_df.loc[mask].sort_values("risk", ascending=False)
    total_filtered = len(filtered)

    p1, p2, p3 = st.columns([1.5, 1, 1])
    page_size = p2.selectbox("Rows per page", [50, 100, 250], index=1)
    total_pages = max(1, (total_filtered + page_size - 1) // page_size)
    page_num = p3.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    start_idx = (int(page_num) - 1) * int(page_size)
    end_idx = min(start_idx + int(page_size), total_filtered)
    p1.markdown(f"Showing **{start_idx + 1 if total_filtered else 0}–{end_idx}** of **{total_filtered:,}** matching flows")

    page_df = filtered.iloc[start_idx:end_idx]

    col_cfg = {
        "row_id": st.column_config.NumberColumn("Row #", format="%d"),
        "severity": "Severity",
        "verdict": "Verdict",
        "risk": st.column_config.ProgressColumn("Risk Score", min_value=0.0, max_value=1.0, format="%.2f"),
        "attack_type": "Predicted Type",
        "actual": "Actual",
        "outcome": "Outcome",
        "proto": "Protocol",
        "service": "Service",
        "state": "State",
        "dur": st.column_config.NumberColumn("Duration (s)", format="%.3f"),
        "sbytes": st.column_config.NumberColumn("Src Bytes", format="%d"),
        "dbytes": st.column_config.NumberColumn("Dst Bytes", format="%d"),
        "rate": st.column_config.NumberColumn("Pkts/s", format="%.1f"),
    }
    st.dataframe(page_df, hide_index=True, width="stretch", height=430, column_config=col_cfg)

    dl1, dl2 = st.columns([1, 3])
    dl1.download_button(
        f"Download filtered CSV ({total_filtered:,} rows)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="nids_filtered_alerts.csv",
        mime="text/csv",
        width="stretch",
    )


@st.fragment
def render_explain_tab():
    st.subheader("Why Was This Flow Flagged?")
    st.caption("Inspect the exact network signals driving any individual prediction.")

    pick_col, row_col = st.columns([1.2, 2])
    quick_modes = ["Highest Risk Threat", "Borderline Alert (Near Threshold)", "Lowest Risk Benign"]
    if has_truth:
        if (res_df["outcome"] == "False alarm").any():
            quick_modes.append("Highest Risk False Alarm")
        if (res_df["outcome"] == "Missed attack").any():
            quick_modes.append("Missed Attack Example")
    quick_modes.append("Custom Row Selection")

    quick_mode = pick_col.selectbox("Quick Pick", quick_modes, index=0)

    order = np.argsort(-risk).tolist()
    default_pos = order[0]
    if quick_mode == "Borderline Alert (Near Threshold)":
        default_pos = int(np.argmin(np.abs(risk - thr)))
    elif quick_mode == "Lowest Risk Benign":
        default_pos = int(np.argmin(risk))
    elif quick_mode == "Highest Risk False Alarm" and has_truth:
        fa_idx = np.where(res_df["outcome"].to_numpy() == "False alarm")[0]
        default_pos = int(fa_idx[np.argmax(risk[fa_idx])])
    elif quick_mode == "Missed Attack Example" and has_truth:
        fn_idx = np.where(res_df["outcome"].to_numpy() == "Missed attack")[0]
        default_pos = int(fn_idx[np.argmax(risk[fn_idx])])

    if quick_mode == "Custom Row Selection":
        pos = row_col.selectbox(
            "Select Flow Record (sorted by highest risk)",
            order,
            format_func=lambda i: f"Row {i}: {res_df['verdict'].iloc[i]} ({res_df['attack_type'].iloc[i]}) — Risk {risk[i]:.2f}"
            + (f" | Actual: {res_df['actual'].iloc[i]}" if has_truth else ""),
        )
    else:
        pos = default_pos
        row_col.info(
            f"Inspecting **Row {pos}** — Verdict: **{res_df['verdict'].iloc[pos]}** "
            f"({res_df['attack_type'].iloc[pos]}), Risk: **{risk[pos]:.3f}**"
            + (f", Actual: **{res_df['actual'].iloc[pos]}** ({res_df['outcome'].iloc[pos]})" if has_truth else "")
        )

    X_row = scored["X"].iloc[[pos]]
    vals, base_val, names, xt_vals, expl = explain_single_row(source_key, model_name, int(pos), X_row)
    res_row = res_df.iloc[pos]

    st.markdown(build_plain_english_summary(int(pos), res_row, X_row, vals, names, scored["benign_medians"]))

    left_exp, right_exp = st.columns([1.3, 1])
    with left_exp:
        top_idx = np.argsort(-np.abs(vals))[:12]
        contrib_df = pd.DataFrame(
            {
                "raw_feature": [names[i] for i in top_idx],
                "feature": [humanize_feature(names[i])[0] for i in top_idx],
                "description": [humanize_feature(names[i])[1] for i in top_idx],
                "impact": [float(vals[i]) for i in top_idx],
                "flow_value": [float(xt_vals[i]) for i in top_idx],
            }
        )
        contrib_df["direction"] = np.where(contrib_df["impact"] >= 0, "Pushes toward Attack", "Pushes toward Benign")
        contrib_df["abs_impact"] = contrib_df["impact"].abs()

        bar = (
            alt.Chart(contrib_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("impact:Q", title="Contribution to Attack Risk (SHAP / Weight)"),
                y=alt.Y("feature:N", sort=alt.SortField("abs_impact", order="descending"), title="Top Driving Features"),
                color=alt.Color(
                    "direction:N",
                    scale=alt.Scale(domain=["Pushes toward Attack", "Pushes toward Benign"], range=["#C8553D", "#1F7A8C"]),
                    title="",
                ),
                tooltip=[
                    alt.Tooltip("feature:N", title="Feature"),
                    alt.Tooltip("impact:Q", title="Impact", format="+.4f"),
                    alt.Tooltip("flow_value:Q", title="Encoded Value", format=".4g"),
                    alt.Tooltip("description:N", title="Meaning"),
                ],
            )
            .properties(height=360)
        )
        zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#4A5568").encode(x="x:Q")
        st.altair_chart(bar + zero_rule, width="stretch")

    with right_exp:
        st.markdown("**Flow Metrics vs. Benign Traffic Median**")
        comp_rows = []
        for col, med in scored["benign_medians"].items():
            cur_val = float(X_row[col].iloc[0])
            label, _ = humanize_feature(col)
            ratio = (cur_val / med) if med and abs(med) > 1e-9 else None
            comp_rows.append(
                {
                    "Metric": label,
                    "This Flow": round(cur_val, 4),
                    "Benign Median": round(float(med), 4),
                    "Ratio": f"{ratio:.1f}x" if ratio is not None else "-",
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch", height=360)

    if expl is not None:
        with st.expander("Show classic Matplotlib SHAP Waterfall Plot (for reports)"):
            plt.close("all")
            shap.plots.waterfall(expl[0], max_display=12, show=False)
            fig = plt.gcf()
            fig.set_size_inches(8, 4.5)
            st.pyplot(fig)
            plt.close(fig)

    with st.expander("Show all 34 input feature values for this flow"):
        raw_t = X_row.T.rename(columns={X_row.index[0]: "Value"}).astype(str)
        raw_t.index.name = "Feature"
        st.dataframe(raw_t, width="stretch")


@st.fragment
def render_simulator_tab():
    st.subheader("Live Single-Flow What-If Simulator")
    st.caption("Test custom network traffic parameters or tweak an existing record to see how the model reacts.")

    X_base_df = scored["X"]
    presets = {
        "Normal Web Browsing (HTTP)": None,
        "Suspicious High-Rate Burst (DoS-like)": None,
        "Port Scan / Reconnaissance-like": None,
        "Copy from Highest-Risk Record": int(np.argmax(risk)),
        "Copy from Lowest-Risk Record": int(np.argmin(risk)),
    }
    preset_choice = st.selectbox("Start from traffic template", list(presets.keys()))

    if presets[preset_choice] is not None:
        base_row = X_base_df.iloc[presets[preset_choice]].copy()
    else:
        # Start from dataset benign median as clean baseline
        base_row = X_base_df.median(numeric_only=True).to_dict()
        for c in nu.CATEGORICAL:
            if c in X_base_df.columns:
                base_row[c] = str(X_base_df[c].mode().iloc[0])
        base_row = pd.Series(base_row)
        if preset_choice == "Normal Web Browsing (HTTP)":
            base_row.update({"proto": "tcp", "service": "http", "state": "FIN", "dur": 0.45, "spkts": 10, "dpkts": 12, "sbytes": 1200, "dbytes": 8400, "rate": 48.0, "tcprtt": 0.015, "synack": 0.008, "ackdat": 0.007})
        elif preset_choice == "Suspicious High-Rate Burst (DoS-like)":
            base_row.update({"proto": "udp", "service": "-", "state": "INT", "dur": 0.00001, "spkts": 2, "dpkts": 0, "sbytes": 200, "dbytes": 0, "rate": 100000.0, "sload": 80000000.0, "dload": 0.0, "ct_src_dport_ltm": 18, "ct_dst_sport_ltm": 18})
        elif preset_choice == "Port Scan / Reconnaissance-like":
            base_row.update({"proto": "tcp", "service": "-", "state": "REQ", "dur": 0.0001, "spkts": 1, "dpkts": 0, "sbytes": 60, "dbytes": 0, "rate": 10000.0, "ct_src_dport_ltm": 25, "ct_dst_sport_ltm": 1, "tcprtt": 0.0})

    proto_vals = sorted(set(X_base_df["proto"].astype(str).unique()).union({"tcp", "udp", "arp", "icmp"}))
    svc_vals = sorted(set(X_base_df["service"].astype(str).unique()).union({"-", "http", "dns", "ftp", "smtp", "ssh"}))
    state_vals = sorted(set(X_base_df["state"].astype(str).unique()).union({"FIN", "CON", "INT", "REQ", "RST"}))

    with st.form("flow_simulator_form"):
        c1, c2, c3, c4 = st.columns(4)
        proto_in = c1.selectbox("Protocol (proto)", proto_vals, index=proto_vals.index(str(base_row.get("proto", "tcp"))) if str(base_row.get("proto", "tcp")) in proto_vals else 0)
        svc_in = c2.selectbox("Service (service)", svc_vals, index=svc_vals.index(str(base_row.get("service", "-"))) if str(base_row.get("service", "-")) in svc_vals else 0)
        state_in = c3.selectbox("State (state)", state_vals, index=state_vals.index(str(base_row.get("state", "FIN"))) if str(base_row.get("state", "FIN")) in state_vals else 0)
        dur_in = c4.number_input("Duration (s)", min_value=0.0, value=float(base_row.get("dur", 0.1)), format="%.5f")

        c5, c6, c7, c8 = st.columns(4)
        sbytes_in = c5.number_input("Source Bytes (sbytes)", min_value=0, value=int(base_row.get("sbytes", 500)), step=100)
        dbytes_in = c6.number_input("Dest Bytes (dbytes)", min_value=0, value=int(base_row.get("dbytes", 500)), step=100)
        spkts_in = c7.number_input("Source Packets (spkts)", min_value=0, value=int(base_row.get("spkts", 6)), step=1)
        dpkts_in = c8.number_input("Dest Packets (dpkts)", min_value=0, value=int(base_row.get("dpkts", 6)), step=1)

        c9, c10, c11, c12 = st.columns(4)
        rate_in = c9.number_input("Packet Rate (pkts/s)", min_value=0.0, value=float(base_row.get("rate", 100.0)), format="%.2f")
        tcprtt_in = c10.number_input("TCP RTT (s)", min_value=0.0, value=float(base_row.get("tcprtt", 0.01)), format="%.4f")
        src_dport_in = c11.number_input("Src->DstPort Conns", min_value=1, value=max(1, int(base_row.get("ct_src_dport_ltm", 1))), step=1)
        dst_sport_in = c12.number_input("Dst->SrcPort Conns", min_value=1, value=max(1, int(base_row.get("ct_dst_sport_ltm", 1))), step=1)

        submitted = st.form_submit_button("Analyze Simulated Flow", type="primary", width="stretch")

    if submitted:
        sim = base_row.copy()
        sim["proto"] = proto_in
        sim["service"] = svc_in
        sim["state"] = state_in
        sim["dur"] = dur_in
        sim["sbytes"] = sbytes_in
        sim["dbytes"] = dbytes_in
        sim["spkts"] = spkts_in
        sim["dpkts"] = dpkts_in
        sim["rate"] = rate_in
        sim["tcprtt"] = tcprtt_in
        sim["synack"] = tcprtt_in * 0.5
        sim["ackdat"] = tcprtt_in * 0.5
        sim["smean"] = (sbytes_in / spkts_in) if spkts_in > 0 else 0.0
        sim["dmean"] = (dbytes_in / dpkts_in) if dpkts_in > 0 else 0.0
        sim["sload"] = (sbytes_in * 8.0 / dur_in) if dur_in > 0 else 0.0
        sim["dload"] = (dbytes_in * 8.0 / dur_in) if dur_in > 0 else 0.0
        sim["ct_src_dport_ltm"] = src_dport_in
        sim["ct_dst_sport_ltm"] = dst_sport_in

        sim_df = pd.DataFrame([sim])[meta["feature_columns"]]
        sim_X = nu.prepare_features(sim_df, meta["feature_columns"])
        sim_risk = float(load_binary_model(model_name).predict_proba(sim_X)[0, 1])
        multi = load_multiclass_model()
        sim_cat = meta["multiclass_classes"][int(multi.predict(sim_X)[0])] if multi is not None else "Attack"
        sim_flag = sim_risk >= thr

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Verdict", "ATTACK" if sim_flag else "BENIGN", border=True)
        r2.metric("Risk Probability", f"{sim_risk:.1%}", f"Threshold: {thr:.0%}", delta_color="off", border=True)
        r3.metric("Estimated Attack Type", sim_cat if sim_flag else "Normal", border=True)

        if sim_flag:
            st.warning(f"Alert triggered! Simulated flow scored **{sim_risk:.3f}** (>= {thr:.2f}) — classified as **{sim_cat}**.", icon="🚨")
        else:
            st.success(f"Allowed! Simulated flow scored **{sim_risk:.3f}** (< {thr:.2f}) — classified as **Benign**.", icon="✅")


@st.fragment
def render_benchmarks_tab():
    st.subheader("Project Model Benchmarks & Evaluation Insights")
    st.caption("Pre-computed evaluation across the full 82,332-row UNSW-NB15 official testing set.")

    tables = load_benchmark_tables()
    if not tables:
        st.info("Benchmark tables not found in `outputs/tables/`.")
        return

    if "binary_results" in tables:
        st.markdown("#### Binary Intrusion Detection Model Comparison (6 Models)")
        bdf = tables["binary_results"].copy()
        if "false_positive_comparison" in tables:
            fpdf = tables["false_positive_comparison"][["model", "tuned_threshold", "fpr_tuned", "recall_tuned"]]
            bdf = bdf.merge(fpdf, on="model", how="left")
        disp = bdf[[
            "model", "test_roc_auc", "test_f1", "test_recall", "test_fpr",
            "tuned_threshold", "recall_tuned", "fpr_tuned", "ms_per_1000_rows"
        ]].sort_values("test_roc_auc", ascending=False)
        st.dataframe(
            disp,
            hide_index=True,
            width="stretch",
            column_config={
                "model": "Model",
                "test_roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                "test_f1": st.column_config.NumberColumn("F1 @ 0.50", format="%.4f"),
                "test_recall": st.column_config.NumberColumn("Recall @ 0.50", format="%.1%"),
                "test_fpr": st.column_config.NumberColumn("FPR @ 0.50", format="%.1%"),
                "tuned_threshold": st.column_config.NumberColumn("Tuned Thr", format="%.2f"),
                "recall_tuned": st.column_config.NumberColumn("Tuned Recall", format="%.1%"),
                "fpr_tuned": st.column_config.NumberColumn("Tuned FPR", format="%.1%"),
                "ms_per_1000_rows": st.column_config.NumberColumn("Latency (ms/1k)", format="%.2f"),
            },
        )
        st.caption(
            "**Takeaway:** Tuning Random Forest's threshold from `0.50` to `0.67` cuts the False Positive Rate in half "
            "(from `29.5%` down to `14.1%`) while keeping attack recall at `94.4%`."
        )

    b1, b2 = st.columns(2)
    if "multiclass_per_class" in tables:
        with b1:
            st.markdown("#### Per-Attack Category Performance (LightGBM)")
            mc = tables["multiclass_per_class"].sort_values("f1-score", ascending=False)
            mc_chart = (
                alt.Chart(mc)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("f1-score:Q", title="F1 Score", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("category:N", sort="-x", title="Category"),
                    color=alt.Color("low_support:N", scale=alt.Scale(domain=[False, True], range=["#1F7A8C", "#E07A5F"]), title="Low Support"),
                    tooltip=[
                        alt.Tooltip("category:N", title="Category"),
                        alt.Tooltip("precision:Q", title="Precision", format=".1%"),
                        alt.Tooltip("recall:Q", title="Recall", format=".1%"),
                        alt.Tooltip("f1-score:Q", title="F1", format=".3f"),
                        alt.Tooltip("support:Q", title="Test Rows", format=","),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(mc_chart, width="stretch")

    if "heldout_attack_category" in tables:
        with b2:
            st.markdown("#### Zero-Day Generalization (Held-Out Attack Types)")
            hd = tables["heldout_attack_category"].sort_values("detected_when_unseen", ascending=False)
            hd_chart = (
                alt.Chart(hd)
                .mark_bar(cornerRadiusEnd=4, color="#2A9D8F")
                .encode(
                    x=alt.X("detected_when_unseen:Q", title="Detection Rate When Unseen in Training", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("held_out_category:N", sort="-x", title="Held-Out Attack"),
                    tooltip=[
                        alt.Tooltip("held_out_category:N", title="Attack"),
                        alt.Tooltip("detected_when_seen:Q", title="Seen Recall", format=".1%"),
                        alt.Tooltip("detected_when_unseen:Q", title="Unseen Recall", format=".1%"),
                        alt.Tooltip("drop:Q", title="Recall Drop", format=".1%"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(hd_chart, width="stretch")

    if "shap_global_importance" in tables:
        st.markdown("#### Top Global Features Driving Intrusion Detection (SHAP)")
        sg = tables["shap_global_importance"].head(15).copy()
        sg["readable"] = sg["feature"].map(lambda f: humanize_feature(f)[0])
        sg_chart = (
            alt.Chart(sg)
            .mark_bar(cornerRadiusEnd=4, color="#1F6F8B")
            .encode(
                x=alt.X("mean_abs_shap:Q", title="Mean |SHAP Value|"),
                y=alt.Y("readable:N", sort="-x", title="Feature"),
                tooltip=[alt.Tooltip("readable:N", title="Feature"), alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP|", format=".4f")],
            )
            .properties(height=320)
        )
        st.altair_chart(sg_chart, width="stretch")


with tab_overview:
    render_overview_tab()

with tab_triage:
    render_triage_tab()

with tab_explain:
    render_explain_tab()

with tab_sim:
    render_simulator_tab()

with tab_bench:
    render_benchmarks_tab()
