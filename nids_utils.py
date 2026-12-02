"""
nids_utils.py - shared helpers for the NIDS capstone project (UNSW-NB15).

Every notebook and the Streamlit app import this file, so the data cleaning,
preprocessing pipeline, models and metrics are defined in exactly one place.
"""
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"
META_PATH = MODEL_DIR / "metadata.json"

TRAIN_FILE = "UNSW_NB15_training-set.csv"
TEST_FILE = "UNSW_NB15_testing-set.csv"
SAMPLE_FILE = "sample_records.csv"

CATEGORICAL = ["proto", "service", "state"]
TARGET_BIN = "label"
TARGET_CAT = "attack_cat"
NON_FEATURES = ["id", TARGET_BIN, TARGET_CAT]
RANDOM_STATE = 42
TREE_MODELS = ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]
LOW_SUPPORT = 500

PALETTE = {"Benign": "#1F7A8C", "Attack": "#C8553D"}


def ensure_dirs():
    for d in (DATA_DIR, MODEL_DIR, FIG_DIR, TAB_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_config(quick=None):
    """Run settings. quick=True (or env NIDS_QUICK=1) gives a fast trial run."""
    if quick is None:
        quick = os.environ.get("NIDS_QUICK", "0") == "1"
    if quick:
        return dict(quick=True, n_iter=2, cv_folds=2, tune_sample=3000,
                    fs_sample=3000, fs_k=15, shap_sample=300, perm_sample=800,
                    perm_repeats=2, rf_trees=30, mc_estimators=60, heldout_max=3)
    return dict(quick=False, n_iter=8, cv_folds=3, tune_sample=40000,
                fs_sample=30000, fs_k=20, shap_sample=3000, perm_sample=5000,
                perm_repeats=3, rf_trees=150, mc_estimators=250, heldout_max=None)


def signed_log1p(x):
    """log1p that is safe for zeros and negatives; tames heavy-tailed traffic features."""
    return np.sign(x) * np.log1p(np.abs(x))


def clean_raw(df):
    """Strip names, unify category labels, turn +/-inf into NaN (decided later per column)."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if TARGET_CAT in df.columns:
        df[TARGET_CAT] = df[TARGET_CAT].astype(str).str.strip().replace({"Backdoors": "Backdoor"})
    for c in CATEGORICAL:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
    if TARGET_BIN in df.columns:
        df[TARGET_BIN] = pd.to_numeric(df[TARGET_BIN], errors="coerce")
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    return df


DATA_EXTENSIONS = (".csv", ".parquet", ".pq", ".feather", ".xlsx", ".json", ".arff", ".zip", ".gz")


def find_data_file(name):
    """
    Locate the training or testing file inside data/. Supported formats: CSV, parquet, feather, Excel (.xlsx),
    JSON, ARFF, and a CSV inside a single-file .zip / .gz. The name only has to contain "training" / "testing".
    """
    tokens = ("training", "train") if name == "train" else ("testing", "test")
    files = [p for p in DATA_DIR.glob("*") if p.is_file() and p.suffix.lower() in DATA_EXTENSIONS
             and any(t in p.stem.lower() for t in tokens) and p.name != SAMPLE_FILE]
    files.sort(key=lambda p: (p.stem.lower() != (TRAIN_FILE if name == "train" else TEST_FILE)[:-4].lower(),
                              p.suffix.lower() != ".csv", p.name))
    if not files:
        found = sorted(p.name for p in DATA_DIR.glob("*") if p.is_file()) if DATA_DIR.exists() else []
        raise FileNotFoundError(
            f"No {name}ing file found in {DATA_DIR}. Its name must contain '{tokens[0]}' and it must be one of "
            f"{', '.join(DATA_EXTENSIONS)}. Files currently in the data folder: {found or 'none'}. "
            f"Other formats (.rar, .7z, .pcap, ...): extract or convert to CSV first.")
    return files[0]


def _read_arff(path):
    from scipy.io import arff
    data, _ = arff.loadarff(path)
    df = pd.DataFrame(data)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
    return df


def _read_any(path):
    ext = path.suffix.lower()
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext == ".feather":
        return pd.read_feather(path)
    if ext == ".xlsx":
        return pd.read_excel(path)
    if ext == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    if ext == ".arff":
        return _read_arff(path)
    try:
        return pd.read_csv(path)
    except ValueError as err:
        raise ValueError(f"Could not read {path.name} as CSV ({err}). If it is a .zip with several files, "
                         f"extract it first and put the training/testing files in the data folder.") from err


def read_raw(name):
    """Read the training or testing file exactly as delivered (no cleaning). CSV or parquet."""
    return _read_any(find_data_file(name))


def load_split(name):
    """name = 'train' or 'test': the official UNSW-NB15 partition, read and lightly cleaned."""
    return clean_raw(read_raw(name))


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def split_xy(df, feats=None):
    feats = feats or feature_columns(df)
    return df[feats].copy(), df[TARGET_BIN].astype(int), df[TARGET_CAT].astype(str)


def prepare_data(drop_duplicates=True, val_size=0.2, train=None, test=None):
    """
    One deterministic data split:
      train (cleaned, de-duplicated) -> X_tr / X_val   (80 / 20, stratified by attack category)
      official testing-set           -> X_test         (never used for fitting, tuning or selection)
    Pass already-cleaned frames via train= / test=, or leave them out to load and clean the files.
    """
    train = load_split("train") if train is None else train
    test = load_split("test") if test is None else test
    feats = feature_columns(train)
    if drop_duplicates:   # duplicates would leak between CV folds; test set is left untouched
        train = train.loc[~train.duplicated(subset=feats + [TARGET_BIN], keep="first")]
    X, yb, yc = split_xy(train, feats)
    X_test, yb_test, yc_test = split_xy(test, feats)
    X_tr, X_val, yb_tr, yb_val, yc_tr, yc_val = train_test_split(
        X, yb, yc, test_size=val_size, stratify=yc, random_state=RANDOM_STATE)
    return dict(feats=feats, X_tr=X_tr, X_val=X_val, X_test=X_test,
                y_tr=yb_tr, y_val=yb_val, y_test=yb_test,
                ycat_tr=yc_tr, ycat_val=yc_val, ycat_test=yc_test,
                train_df=train, test_df=test)


def prepare_features(df, feature_columns_):
    """Used by the dashboard: validate and order an uploaded dataframe."""
    df = clean_raw(df)
    missing = [c for c in feature_columns_ if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} required column(s): {', '.join(missing[:8])}"
                         + (" ..." if len(missing) > 8 else ""))
    X = df[feature_columns_].copy()
    for c in X.columns:
        if c not in CATEGORICAL:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


def add_features(X):
    """Feature engineering: derived traffic features (only created when their inputs exist)."""
    X = pd.DataFrame(X).copy()
    have = lambda *cols: all(c in X.columns for c in cols)
    if have("sbytes", "dbytes"):
        X["total_bytes"] = X["sbytes"] + X["dbytes"]
        X["bytes_ratio"] = (X["sbytes"] + 1) / (X["dbytes"] + 1)
    if have("spkts", "dpkts"):
        X["total_pkts"] = X["spkts"] + X["dpkts"]
        X["pkts_ratio"] = (X["spkts"] + 1) / (X["dpkts"] + 1)
    if have("sloss", "dloss", "spkts", "dpkts"):
        X["loss_ratio"] = (X["sloss"] + X["dloss"]) / (X["spkts"] + X["dpkts"] + 1)
    if have("sttl", "dttl"):
        X["ttl_diff"] = X["sttl"] - X["dttl"]
    return X


def engineered_names(columns):
    cols, out = set(columns), []
    if {"sbytes", "dbytes"} <= cols:
        out += ["total_bytes", "bytes_ratio"]
    if {"spkts", "dpkts"} <= cols:
        out += ["total_pkts", "pkts_ratio"]
    if {"sloss", "dloss", "spkts", "dpkts"} <= cols:
        out += ["loss_ratio"]
    if {"sttl", "dttl"} <= cols:
        out += ["ttl_diff"]
    return out


def _fe_names_out(transformer, input_features):
    return np.array(list(input_features) + engineered_names(input_features), dtype=object)


def build_preprocessor(X, scale=False):
    """
    Feature engineering -> impute -> (log + scale for linear models only) -> one-hot encode categories.
    It is always placed inside a Pipeline, so it is fitted on training data only
    and applied unchanged to validation, test and dashboard inputs.
    """
    cat = [c for c in CATEGORICAL if c in X.columns]
    num = [c for c in X.columns if c not in cat] + engineered_names(X.columns)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps += [("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                      ("scale", StandardScaler())]
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=0.01, sparse_output=False)),
    ])
    columns = ColumnTransformer([("num", Pipeline(num_steps), num), ("cat", cat_pipe, cat)],
                                verbose_feature_names_out=False)
    return Pipeline([("fe", FunctionTransformer(add_features, feature_names_out=_fe_names_out)),
                     ("columns", columns)])


def make_pipeline(X, scale, estimator):
    return Pipeline([("pre", build_preprocessor(X, scale)), ("clf", clone(estimator))])


def fast_jobs(pipe):
    """Use all CPU cores for the final fit of the models that support it."""
    if isinstance(pipe.named_steps["clf"], (RandomForestClassifier, XGBClassifier, LGBMClassifier)):
        pipe.set_params(clf__n_jobs=-1)
    return pipe


def safe_n_iter(params, n_iter):
    """RandomizedSearchCV fails if n_iter exceeds a purely discrete grid."""
    if all(isinstance(v, (list, tuple)) for v in params.values()):
        size = int(np.prod([len(v) for v in params.values()]))
        return min(n_iter, size)
    return n_iter


def model_zoo(y_train=None, rf_trees=150):
    """Binary task: name -> (needs_scaling, estimator, hyper-parameter search space)."""
    spw = 1.0
    if y_train is not None:
        y = np.asarray(y_train)
        spw = float((y == 0).sum() / max((y == 1).sum(), 1))
    return {
        "Logistic Regression": (True,
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"clf__C": loguniform(1e-2, 1e2)}),
        "Decision Tree": (False,
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__max_depth": [6, 10, 15, 25], "clf__min_samples_leaf": [1, 5, 20, 50]}),
        "Random Forest": (False,
            RandomForestClassifier(n_estimators=rf_trees, class_weight="balanced_subsample",
                                   n_jobs=1, random_state=RANDOM_STATE),
            {"clf__max_depth": [12, 20, 30], "clf__min_samples_leaf": [2, 5, 10],
             "clf__max_features": ["sqrt", 0.5]}),
        # A kernel SVM is too slow on this data, so a linear SVM (with calibrated
        # probabilities) is used instead - the proposal allows this substitution.
        "Linear SVM": (True,
            CalibratedClassifierCV(LinearSVC(class_weight="balanced", dual="auto", max_iter=5000), cv=3),
            {"clf__estimator__C": loguniform(1e-2, 1e1)}),
        "XGBoost": (False,
            XGBClassifier(n_estimators=300, tree_method="hist", eval_metric="logloss",
                          scale_pos_weight=spw, n_jobs=1, random_state=RANDOM_STATE),
            {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [4, 6, 8],
             "clf__learning_rate": loguniform(0.03, 0.3), "clf__subsample": [0.7, 0.9, 1.0],
             "clf__colsample_bytree": [0.7, 0.9, 1.0]}),
        "LightGBM": (False,
            LGBMClassifier(n_estimators=300, class_weight="balanced", n_jobs=1,
                           random_state=RANDOM_STATE, verbose=-1),
            {"clf__n_estimators": [200, 300, 500], "clf__learning_rate": loguniform(0.03, 0.3),
             "clf__num_leaves": [31, 63, 127], "clf__min_child_samples": [20, 50, 100],
             "clf__colsample_bytree": [0.7, 0.9, 1.0]}),
    }


def multiclass_zoo(n_estimators=250, rf_trees=150):
    """Multiclass task (benign + attack categories): name -> (needs_scaling, estimator)."""
    return {
        "Logistic Regression": (True, LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision Tree": (False, DecisionTreeClassifier(max_depth=15, min_samples_leaf=5,
                                                        class_weight="balanced", random_state=RANDOM_STATE)),
        "Random Forest": (False, RandomForestClassifier(n_estimators=rf_trees, max_depth=20, min_samples_leaf=3,
                                                        class_weight="balanced_subsample", n_jobs=-1,
                                                        random_state=RANDOM_STATE)),
        "XGBoost": (False, XGBClassifier(n_estimators=n_estimators, max_depth=6, learning_rate=0.1,
                                         tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE)),
        "LightGBM": (False, LGBMClassifier(n_estimators=n_estimators, learning_rate=0.1, num_leaves=63,
                                           class_weight="balanced", n_jobs=-1,
                                           random_state=RANDOM_STATE, verbose=-1)),
    }


def mi_score(X, y):
    """Mutual information on a <=20k-row subsample (keeps feature selection fast). Used by SelectKBest."""
    X, y = np.asarray(X), np.asarray(y)
    n = min(len(X), 20000)
    idx = np.random.RandomState(RANDOM_STATE).choice(len(X), n, replace=False)
    return mutual_info_classif(X[idx], y[idx], random_state=RANDOM_STATE)


def evaluate_binary(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y_true, y_pred),
                precision=precision_score(y_true, y_pred, zero_division=0),
                recall=recall_score(y_true, y_pred, zero_division=0),
                f1=f1_score(y_true, y_pred, zero_division=0),
                macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
                roc_auc=roc_auc_score(y_true, y_prob),
                pr_auc=average_precision_score(y_true, y_prob),
                fpr=fp / max(fp + tn, 1),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def evaluate_multiclass(y_true, y_pred):
    return dict(accuracy=accuracy_score(y_true, y_pred),
                macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
                weighted_f1=f1_score(y_true, y_pred, average="weighted", zero_division=0),
                macro_recall=recall_score(y_true, y_pred, average="macro", zero_division=0))


def ms_per_1000(model, X, n=20000):
    """Inference time: milliseconds needed to score 1,000 records."""
    Xs = X.iloc[:n]
    t0 = time.perf_counter()
    model.predict_proba(Xs)
    return (time.perf_counter() - t0) / max(len(Xs), 1) * 1e6


def threshold_for_max_fpr(y_true, y_prob, max_fpr=0.05):
    """Highest-recall threshold whose false-positive rate stays <= max_fpr (pick it on validation data)."""
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    ok = np.where(fpr <= max_fpr)[0]
    i = ok[np.argmax(tpr[ok])]
    return float(min(thr[i], 1.0))


def set_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold", "axes.titlesize": 12})


def save_fig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")


def plot_confusion(cm, labels, title="", normalize=True, ax=None):
    cm = np.asarray(cm)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    shown = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None) if normalize else cm
    annot = np.array([[f"{shown[i, j]:.1%}\n({cm[i, j]:,})" if normalize else f"{cm[i, j]:,}"
                       for j in range(cm.shape[1])] for i in range(cm.shape[0])])
    sns.heatmap(shown, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=labels, yticklabels=labels, annot_kws={"fontsize": 8})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    return ax


def get_tree_explainer(clf):
    import shap
    return shap.TreeExplainer(clf)


def shap_explanation(explainer, X_dense, feature_names):
    """SHAP values for the 'attack' class as a shap.Explanation (works for DT / RF / XGB / LightGBM)."""
    import shap
    sv = explainer(np.asarray(X_dense), check_additivity=False)
    values, base = sv.values, sv.base_values
    if values.ndim == 3:                       # (rows, features, classes) -> attack class
        values = values[:, :, 1]
        base = base[:, 1] if np.ndim(base) == 2 else base
    return shap.Explanation(values=values, base_values=base, data=np.asarray(X_dense),
                            feature_names=list(feature_names))


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, cls=_Encoder), encoding="utf-8")


def load_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def update_meta(**kwargs):
    """Merge keys into models/metadata.json (the dashboard reads this file)."""
    meta = load_json(META_PATH, {})
    meta.update(kwargs)
    save_json(meta, META_PATH)
    return meta


def slug(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")
