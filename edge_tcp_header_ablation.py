"""Experiment 3 -- Edge-IIoTset targeted TCP header ablation.
Standalone companion to edge_strategies.py and Xai eval2.py from the supplied repository.
CV: full vs minus six top-ranked TCP fields; RF and XGBoost, four strategies.
SHAP: separate original 80:20 protocol, identical pool/subsamples and common correct cases.
No post-ablation deduplication. No changes to existing results.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, precision_recall_fscore_support)
from scipy.stats import wilcoxon, rankdata
from xgboost import XGBClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
import shap

warnings.filterwarnings("ignore", category=FutureWarning)
DATA_PATH = r"C:\Users\Administrator\OneDrive\Desktop\edge\ML-EdgeIIoT-dataset.csv"
LABEL_COL = "Attack_type"
BINARY_LABEL_COL = "Attack_label"
N_FOLDS = 10
CV_SEED = 42
SEED = 42
N_RUNS = 5
MAX_TRAIN_PER_CLASS = 5000
SUBSAMPLE_FRAC = 0.8
PER_CLASS_CANDIDATES = 40
PER_CLASS_EXPLAIN = 10
MAX_EXPLAIN = 200
K_LIST = [1, 3, 5, 10]
STAB_K = [3, 5, 10]
N_RANDOM = 10
FORCE_NUMERIC_TEXT = True  # corrected original XAI script
STRATEGIES = ("None", "ClassWeight", "RandomOverSampler", "SMOTE")
MODELS = ("RandomForest", "XGBoost")
ARMS = ("Full", "WithoutTop6TCP")
REMOVE = ("tcp.seq", "tcp.ack", "tcp.flags", "tcp.len", "tcp.ack_raw", "tcp.checksum")
METRICS = ("Accuracy", "Balanced Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1")
DROP_COLS = [
    "frame.time", "ip.src_host", "ip.dst_host",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "icmp.transmit_timestamp",
    "http.file_data", "http.request.uri.query", "http.request.full_uri",
    "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port",
    "mqtt.msg",
]

def preprocess_features(X_train, X_test):
    """Impute, label-encode text columns, scale numeric columns.
    Returns the transformed frames and the names of the label-encoded (categorical) columns."""
    X_train = X_train.copy()
    X_test = X_test.copy()

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    object_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    for c in object_cols[:]:
        train_conv = pd.to_numeric(X_train[c], errors="coerce")
        test_conv = pd.to_numeric(X_test[c], errors="coerce")
        if train_conv.notna().mean() > 0.95:
            X_train[c] = train_conv
            X_test[c] = test_conv
            numeric_cols.append(c)
            object_cols.remove(c)

    cat_cols = []
    for c in object_cols:
        le = LabelEncoder()
        tr = X_train[c].fillna("MISSING").astype(str)
        te = X_test[c].fillna("MISSING").astype(str)
        le.fit(tr)
        mapping = {cls: i for i, cls in enumerate(le.classes_)}
        X_train[c] = tr.map(mapping).astype(int)
        X_test[c] = te.map(lambda x: mapping.get(x, -1)).astype(int)
        cat_cols.append(c)

    for c in numeric_cols:
        med = X_train[c].median()
        X_train[c] = X_train[c].fillna(med)
        X_test[c] = X_test[c].fillna(med)

    scaler = StandardScaler()
    if numeric_cols:
        X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
        X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    return X_train, X_test, cat_cols


# =========================================================
# RESAMPLING
# =========================================================

def make_sampler(strategy, seed):
    if strategy == "RandomOverSampler":
        return RandomOverSampler(random_state=seed)
    if strategy == "SMOTE":
        return SMOTE(random_state=seed, k_neighbors=5)
    raise ValueError(strategy)

def resample(strategy, X, y, seed, cat_idx):
    """Oversample every minority class up to the majority-class size (training fold only).
    Label-encoded categorical columns are snapped back to valid integer codes after interpolation."""
    sampler = make_sampler(strategy, seed)
    Xr, yr = sampler.fit_resample(X, y)
    for i in cat_idx:
        lo, hi = X[:, i].min(), X[:, i].max()
        Xr[:, i] = np.clip(np.rint(Xr[:, i]), lo, hi)
    return Xr, yr


# =========================================================
# MODELS
# =========================================================

def fit_model(name, X, y, seed, class_weighting=False):
    if name == "RandomForest":
        m = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1,
                                   class_weight="balanced" if class_weighting else None)
        return m.fit(X, y)
    if name == "XGBoost":
        m = XGBClassifier(n_estimators=100, eval_metric="mlogloss", random_state=seed, n_jobs=-1)
        if class_weighting:
            return m.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        return m.fit(X, y)
    raise ValueError(name)

def evaluate(model, X_test, y_test, n_classes):
    y_pred = model.predict(X_test)
    row = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
        "Macro Precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    _, _, f1_pc, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=np.arange(n_classes), zero_division=0)
    return row, f1_pc


def holm_adjust(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj

def preprocess_xai(X_train, X_test):
    X_train, X_test = X_train.copy(), X_test.copy()
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    object_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    for c in object_cols[:]:
        tr = pd.to_numeric(X_train[c], errors="coerce")
        te = pd.to_numeric(X_test[c], errors="coerce")
        if FORCE_NUMERIC_TEXT or tr.notna().mean() > 0.95:
            X_train[c], X_test[c] = tr, te
            numeric_cols.append(c)
            object_cols.remove(c)

    for c in object_cols:
        le = LabelEncoder()
        tr = X_train[c].fillna("MISSING").astype(str)
        te = X_test[c].fillna("MISSING").astype(str)
        le.fit(tr)
        mp = {cls: i for i, cls in enumerate(le.classes_)}
        X_train[c] = tr.map(mp).astype(int)
        X_test[c] = te.map(lambda x: mp.get(x, -1)).astype(int)

    for c in numeric_cols:
        med = X_train[c].median()
        X_train[c] = X_train[c].fillna(med)
        X_test[c] = X_test[c].fillna(med)

    if numeric_cols:
        sc = StandardScaler()
        X_train[numeric_cols] = sc.fit_transform(X_train[numeric_cols])
        X_test[numeric_cols] = sc.transform(X_test[numeric_cols])
    return X_train, X_test

def cap_per_class(idx, y, cap, rng):
    out = []
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        if len(ci) > cap:
            ci = rng.choice(ci, size=cap, replace=False)
        out.append(ci)
    return np.concatenate(out)


def sample_per_class(idx, y, per_class, rng):
    out = []
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        if len(ci) > per_class:
            ci = rng.choice(ci, size=per_class, replace=False)
        out.append(ci)
    return np.concatenate(out)


# =========================================================
# EXPLAINERS
# =========================================================

def shap_attributions(rf, Xe, cidx):
    """SHAP values of the TRUE class (= predicted class, instances are filtered to be correct)."""
    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(Xe, check_additivity=False)
    if isinstance(sv, list):                       # older shap: list of K arrays (n, f)
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    n = Xe.shape[0]
    if sv.ndim != 3 or sv.shape[0] != n:
        raise RuntimeError(f"Unexpected SHAP output shape {sv.shape}; expected (n, features, classes)")
    return sv[np.arange(n), :, cidx]

def deletion_scores(rf, Xe, cidx, A, med, k_list):
    """Remove the top-k most SUPPORTIVE features (largest signed attribution for the class)."""
    n = Xe.shape[0]
    rows = np.arange(n)[:, None]
    p0 = rf.predict_proba(Xe)[np.arange(n), cidx]
    order = np.argsort(-A, axis=1)
    out = {}
    for k in k_list:
        Xm = Xe.copy()
        cols = order[:, :k]
        Xm[rows, cols] = med[cols]
        proba = rf.predict_proba(Xm)
        out[k] = (p0 - proba[np.arange(n), cidx], (proba.argmax(1) != cidx).astype(float))
    return out


def random_deletion_scores(rf, Xe, cidx, med, k_list, rng):
    n, f = Xe.shape
    rows = np.arange(n)[:, None]
    p0 = rf.predict_proba(Xe)[np.arange(n), cidx]
    acc = {k: [np.zeros(n), np.zeros(n)] for k in k_list}
    for _ in range(N_RANDOM):
        order = rng.random((n, f)).argsort(axis=1)
        for k in k_list:
            Xm = Xe.copy()
            cols = order[:, :k]
            Xm[rows, cols] = med[cols]
            proba = rf.predict_proba(Xm)
            acc[k][0] += (p0 - proba[np.arange(n), cidx]) / N_RANDOM
            acc[k][1] += (proba.argmax(1) != cidx) / N_RANDOM
    return {k: (v[0], v[1]) for k, v in acc.items()}


def topk_mask(A, k):
    idx = np.argpartition(-np.abs(A), k - 1, axis=1)[:, :k]
    m = np.zeros(A.shape, dtype=bool)
    m[np.arange(A.shape[0])[:, None], idx] = True
    return m


def jaccard_topk(A, B, k):
    ma, mb = topk_mask(A, k), topk_mask(B, k)
    inter = (ma & mb).sum(1)
    union = (ma | mb).sum(1)
    return inter / union


def spearman_rows(A, B):
    ra = rankdata(np.abs(A), axis=1)
    rb = rankdata(np.abs(B), axis=1)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra * rb).sum(1) / den

def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(tmp, index=False)
    os.replace(tmp, path)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def sha_array(a):
    return hashlib.sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


def load_edge(path):
    # Exactly the original edge_strategies.py row cleaning, before ablation.
    df = pd.read_csv(path, low_memory=False)
    raw_shape = list(df.shape)
    df = df.drop(columns=[c for c in DROP_COLS + [BINARY_LABEL_COL] if c in df.columns])
    df = df.dropna(subset=[LABEL_COL]).reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    constants = [c for c in df.columns if c != LABEL_COL and df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=constants)
    le = LabelEncoder()
    y = le.fit_transform(df[LABEL_COL])
    X = df.drop(columns=[LABEL_COL])
    missing = sorted(set(REMOVE) - set(X.columns))
    if missing:
        raise ValueError(f"Required ablation features missing after original cleaning: {missing}")
    info = {"raw_shape": raw_shape, "duplicates_removed": before - len(df),
            "rows": len(X), "full_features": list(X.columns),
            "ablated_features": [c for c in X.columns if c not in REMOVE],
            "removed_constant_columns": constants, "class_names": list(le.classes_),
            "class_counts": {str(c): int(np.sum(y == i)) for i, c in enumerate(le.classes_)},
            "label_sha256": sha_array(y)}
    return X, y, list(le.classes_), info


def feature_arm(X, arm):
    return X if arm == "Full" else X.drop(columns=list(REMOVE))


def read_ck(path, ident):
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["identity"] != ident:
        raise RuntimeError(f"Checkpoint mismatch: {path}")
    return data


def cv_summary(out):
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted((out / "cv_checkpoints").glob("*.json"))]
    if not records:
        return
    keys = ["Arm", "Fold", "Strategy", "Model"]
    r = pd.DataFrame([x["result"] for x in records]).sort_values(keys)
    if r.duplicated(keys).any():
        raise RuntimeError("Duplicate CV keys")
    pc = pd.DataFrame([v for x in records for v in x["per_class"]])
    atomic_csv(out / "cv_all_results.csv", r)
    atomic_csv(out / "cv_per_class.csv", pc)
    groups = ["Arm", "Strategy", "Model"]
    agg = r.groupby(groups)[list(METRICS)].agg(["mean", "std"])
    agg.columns = [f"{m} {s}" for m, s in agg.columns]
    agg["Folds"] = r.groupby(groups).size()
    atomic_csv(out / "cv_summary_mean_std.csv", agg.reset_index())
    atomic_csv(out / "cv_per_class_mean.csv", pc.groupby(groups + ["Class"])[
        ["Precision", "Recall", "F1"]].mean().reset_index())
    match = ["Fold", "Strategy", "Model", "Test SHA256", "Train SHA256"]
    paired = r[r.Arm == ARMS[0]].merge(r[r.Arm == ARMS[1]], on=match,
                suffixes=("_full", "_ablated"), validate="one_to_one")
    for m in METRICS:
        paired[f"{m} delta"] = paired[f"{m}_ablated"] - paired[f"{m}_full"]
    atomic_csv(out / "cv_paired_fold_differences.csv", paired)
    rows, tests = [], []
    for (strategy, model), sub in paired.groupby(["Strategy", "Model"]):
        for m in METRICS:
            d = sub[f"{m} delta"].to_numpy()
            rows.append({"Strategy": strategy, "Model": model, "Metric": m,
                         "Paired folds": len(d), "Full mean": sub[f"{m}_full"].mean(),
                         "Ablated mean": sub[f"{m}_ablated"].mean(), "Mean delta": d.mean(),
                         "SD delta": d.std(ddof=1) if len(d) > 1 else np.nan})
            if len(d) == N_FOLDS and m in ("Macro F1", "Balanced Accuracy"):
                p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
                tests.append({"Strategy": strategy, "Model": model, "Metric": m,
                              "Paired folds": len(d), "Mean delta": d.mean(), "p-value": p})
    atomic_csv(out / "cv_paired_summary.csv", pd.DataFrame(rows, columns=[
        "Strategy", "Model", "Metric", "Paired folds", "Full mean", "Ablated mean",
        "Mean delta", "SD delta"]))
    expected = len(ARMS) * N_FOLDS * len(STRATEGIES) * len(MODELS)
    complete = len(r) == expected and len(paired) == expected // 2
    if complete:
        t = pd.DataFrame(tests)
        for m in ("Macro F1", "Balanced Accuracy"):
            idx = t.index[t.Metric == m]
            t.loc[idx, "p-value (Holm)"] = holm_adjust(t.loc[idx, "p-value"].values)
        atomic_csv(out / "cv_exploratory_wilcoxon.csv", t)
    atomic_json(out / "cv_progress.json", {"completed_runs": len(r),
                "expected_runs": expected, "complete": complete})
    print(f"CV progress {len(r)}/{expected}", flush=True)


def cv_phase(X, y, classes, out, max_fold):
    (out / "cv_checkpoints").mkdir(exist_ok=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        if fold > max_fold:
            break
        seed = CV_SEED + fold
        for arm in ARMS:
            identity = {"fold": fold, "arm": arm, "seed": seed,
                        "train_sha256": sha_array(tr), "test_sha256": sha_array(te)}
            paths = {(s, m): out / "cv_checkpoints" / f"fold_{fold:02d}_{arm}_{s}_{m}.json"
                     for s in STRATEGIES for m in MODELS}
            pending = {(s, m) for (s, m), path in paths.items()
                       if read_ck(path, {**identity, "strategy": s, "model": m}) is None}
            if not pending:
                print(f"CV fold {fold} {arm}: complete; skipping", flush=True)
                continue
            # Same original preprocessing; no split/duplicate operation after feature removal.
            xx = feature_arm(X, arm)
            a, b, cat = preprocess_features(xx.iloc[tr], xx.iloc[te])
            cat_idx = [a.columns.get_loc(c) for c in cat]
            a, b = a.values.astype(float), b.values.astype(float)
            del xx
            yt, ye = y[tr], y[te]
            for strategy in STRATEGIES:
                names = [m for m in MODELS if (strategy, m) in pending]
                if not names:
                    continue
                try:
                    af, yf = (a, yt) if strategy in ("None", "ClassWeight") else resample(
                        strategy, a, yt, seed, cat_idx)
                    for model in names:
                        start = time.time()
                        clf = fit_model(model, af, yf, seed, strategy == "ClassWeight")
                        row, f1_pc = evaluate(clf, b, ye, len(classes))
                        yp = clf.predict(b)
                        pr, re, _, support = precision_recall_fscore_support(
                            ye, yp, labels=np.arange(len(classes)), zero_division=0)
                        base = {"Arm": arm, "Fold": fold, "Strategy": strategy, "Model": model}
                        record = {"identity": {**identity, "strategy": strategy, "model": model},
                                  "result": {**base, "Seed": seed, "Features": a.shape[1],
                                             "Train rows": len(yt), "Fitted rows": len(yf),
                                             "Test rows": len(ye), "Train SHA256": identity["train_sha256"],
                                             "Test SHA256": identity["test_sha256"], **row,
                                             "Seconds": time.time() - start},
                                  "per_class": [{**base, "Class": c, "Precision": float(pr[i]),
                                                 "Recall": float(re[i]), "F1": float(f1_pc[i]),
                                                 "Support": int(support[i])}
                                                for i, c in enumerate(classes)]}
                        atomic_json(paths[(strategy, model)], record)
                        print(f"CV fold {fold}/{N_FOLDS} {arm} {strategy} {model}: "
                              f"Macro-F1={row['Macro F1']:.4f}", flush=True)
                        del clf
                        gc.collect()
                        cv_summary(out)
                    del af, yf
                except Exception as e:
                    with (out / "failures.txt").open("a", encoding="utf-8") as f:
                        f.write(f"CV fold {fold} {arm} {strategy}: {type(e).__name__}: {e}\n")
                    raise
            del a, b
            gc.collect()
    cv_summary(out)


def nanmean(v):
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def shap_phase(X, y, classes, out):
    # No use of CV model fits: reproduce the separate corrected original SHAP protocol.
    done = out / "shap_progress.json"
    if done.exists() and json.loads(done.read_text(encoding="utf-8")).get("complete"):
        print("SHAP already complete; skipping.", flush=True)
        return
    rng = np.random.default_rng(SEED)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED)
    pool = cap_per_class(tr, y, MAX_TRAIN_PER_CLASS, rng)
    cand = sample_per_class(te, y, PER_CLASS_CANDIDATES, rng)
    yc, yp = y[cand], y[pool]
    subs = [np.random.default_rng(SEED + 100 + r).choice(
        len(pool), size=int(SUBSAMPLE_FRAC * len(pool)), replace=False) for r in range(N_RUNS)]
    atomic_json(out / "shap_split.json", {"train_sha256": sha_array(tr), "test_sha256": sha_array(te),
        "pool_sha256": sha_array(pool), "candidate_sha256": sha_array(cand),
        "subsample_sha256": [sha_array(pool[s]) for s in subs],
        "pool_rows": len(pool), "candidate_rows": len(cand),
        "train_rows_per_forest": len(subs[0])})
    data, models, predictions = {}, {}, {}
    for arm in ARMS:
        xx = feature_arm(X, arm)
        a, b = preprocess_xai(xx.iloc[pool], xx.iloc[cand])
        names = list(a.columns)
        a, b = a.values.astype(float), b.values.astype(float)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Non-finite XAI features in {arm}; check original preprocessing.")
        data[arm] = (names, b, np.median(a, axis=0))
        models[arm] = []
        predictions[arm] = []
        for r, sub in enumerate(subs):
            rf = RandomForestClassifier(n_estimators=100, random_state=SEED + r, n_jobs=-1)
            rf.fit(a[sub], yp[sub])
            if not np.array_equal(rf.classes_, np.arange(len(classes))):
                raise RuntimeError("Missing class in SHAP training subsample")
            models[arm].append(rf)
            predictions[arm].append(rf.predict(b))
            print(f"SHAP training {arm} forest {r+1}/{N_RUNS}", flush=True)
        del a, b, xx
        gc.collect()
    ok = {arm: np.all(np.asarray(predictions[arm]) == yc[None, :], axis=0) for arm in ARMS}
    common = ok[ARMS[0]] & ok[ARMS[1]]
    keep = sample_per_class(np.flatnonzero(common), yc, PER_CLASS_EXPLAIN, rng) if common.any() else np.array([], dtype=int)
    if len(keep) > MAX_EXPLAIN:
        keep = rng.choice(keep, size=MAX_EXPLAIN, replace=False)
    keep = np.sort(keep)
    coverage = [{"Class": c, "Candidates": int((yc == i).sum()),
                 "Full correct all 5": int((ok[ARMS[0]] & (yc == i)).sum()),
                 "Ablated correct all 5": int((ok[ARMS[1]] & (yc == i)).sum()),
                 "Common correct all 10": int((common & (yc == i)).sum()),
                 "Explained common": int((yc[keep] == i).sum())} for i, c in enumerate(classes)]
    atomic_csv(out / "shap_class_coverage.csv", pd.DataFrame(coverage))
    selected = np.zeros(len(cand), dtype=bool)
    selected[keep] = True
    cand_df = pd.DataFrame({"Clean row index": cand, "True class": [classes[i] for i in yc],
                            "Full all correct": ok[ARMS[0]], "Ablated all correct": ok[ARMS[1]],
                            "Common selected": selected})
    for arm in ARMS:
        for r, pred in enumerate(predictions[arm]):
            cand_df[f"{arm} run {r+1} prediction"] = [classes[i] for i in pred]
    atomic_csv(out / "shap_candidate_predictions.csv", cand_df)
    if len(keep) == 0:
        raise RuntimeError("No common correctly classified candidates; see coverage CSV. No SHAP comparison.")
    print(f"SHAP common explained instances={len(keep)}, classes={len(np.unique(yc[keep]))}", flush=True)
    cidx = yc[keep]
    attrs, fidelity, importance, per_class, local_rows, timing = {}, [], [], [], [], []
    for arm in ARMS:
        names, b, med = data[arm]
        Xe = b[keep]
        attrs[arm] = []
        for r, rf in enumerate(models[arm]):
            start = time.time()
            A = shap_attributions(rf, Xe, cidx)
            if A.shape != Xe.shape or not np.isfinite(A).all():
                raise RuntimeError(f"Unexpected SHAP array {A.shape}; expected {Xe.shape}")
            timing.append({"Arm": arm, "Run": r+1, "Seconds per explanation": (time.time()-start)/len(keep)})
            attrs[arm].append(A)
            for j, f in enumerate(names):
                local_rows.extend({"Arm": arm, "Run": r+1, "Clean row index": int(cand[pos]),
                                   "True class": classes[cidx[i]], "Feature": f, "SHAP": float(A[i,j])}
                                  for i, pos in enumerate(keep))
            for method, res in [("SHAP", deletion_scores(rf, Xe, cidx, A, med, K_LIST)),
                                ("Random", random_deletion_scores(rf, Xe, cidx, med, K_LIST,
                                     np.random.default_rng(SEED+200+r)))]:
                for k, (drop, flip) in res.items():
                    fidelity.append({"Arm": arm, "Run": r+1, "Method": method, "k": k,
                                     "Mean prob. drop": np.mean(drop), "Prediction flip rate": np.mean(flip),
                                     "Explained instances": len(keep)})
            print(f"SHAP values and fidelity {arm} run {r+1}/{N_RUNS}", flush=True)
        stack = np.stack(attrs[arm])
        v = np.abs(stack).mean((0,1))
        total = v.sum()
        ranks = rankdata(-v, method="min")
        for j, name in enumerate(names):
            importance.append({"Arm": arm, "Feature": name, "Mean |SHAP|": v[j],
                               "Attribution share": v[j]/total if total else np.nan,
                               "Rank": int(ranks[j])})
        for i, c in enumerate(classes):
            ix = cidx == i
            if ix.any():
                v = np.abs(stack[:, ix, :]).mean((0,1))
                per_class.extend({"Arm": arm, "Class": c, "Feature": f, "Mean |SHAP|": v[j],
                                  "Instances": int(ix.sum())} for j,f in enumerate(names))
    imp = pd.DataFrame(importance).sort_values(["Arm","Rank","Feature"])
    atomic_csv(out / "shap_global_importance.csv", imp)
    atomic_csv(out / "shap_importance_by_class.csv", pd.DataFrame(per_class))
    atomic_csv(out / "shap_local_attributions.csv", pd.DataFrame(local_rows))
    a = imp[imp.Arm == ARMS[0]].drop(columns="Arm")
    b = imp[imp.Arm == ARMS[1]].drop(columns="Arm")
    cmp = a.merge(b, on="Feature", suffixes=("_full","_ablated"), how="outer", indicator=True)
    cmp["Removed"] = cmp.Feature.isin(REMOVE)
    # Missing SHAP for removed columns is intentional, not zero attribution.
    cmp["Mean |SHAP| delta"] = cmp["Mean |SHAP|_ablated"] - cmp["Mean |SHAP|_full"]
    atomic_csv(out / "shap_feature_comparison.csv", cmp)
    f = pd.DataFrame(fidelity)
    atomic_csv(out / "shap_fidelity_per_run.csv", f)
    agg = f.groupby(["Arm","Method","k"])[["Mean prob. drop","Prediction flip rate"]].agg(["mean","std"])
    agg.columns = [f"{m} {s}" for m,s in agg.columns]
    atomic_csv(out / "shap_fidelity_summary.csv", agg.reset_index())
    paired = f[f.Arm == ARMS[0]].merge(f[f.Arm == ARMS[1]], on=["Run","Method","k"],
                                      suffixes=("_full","_ablated"))
    paired["Prob drop delta"] = paired["Mean prob. drop_ablated"] - paired["Mean prob. drop_full"]
    paired["Flip rate delta"] = paired["Prediction flip rate_ablated"] - paired["Prediction flip rate_full"]
    atomic_csv(out / "shap_fidelity_paired.csv", paired)
    atomic_csv(out / "shap_explanation_time.csv", pd.DataFrame(timing))
    stab = []
    for arm in ARMS:
        for a,b in itertools.combinations(range(N_RUNS),2):
            A,B=attrs[arm][a],attrs[arm][b]
            for k in STAB_K:
                stab.append({"Arm":arm,"Run A":a+1,"Run B":b+1,
                             "Metric":f"Jaccard top-{k}","Value":nanmean(jaccard_topk(A,B,k))})
            stab.append({"Arm":arm,"Run A":a+1,"Run B":b+1,"Metric":"Spearman |SHAP| ranks",
                         "Value":nanmean(spearman_rows(A,B))})
    s=pd.DataFrame(stab)
    atomic_csv(out / "shap_stability_per_pair.csv",s)
    atomic_csv(out / "shap_stability_summary.csv", s.groupby(["Arm","Metric"]).Value.agg(["mean","std","count"]).reset_index())
    # Compare same runs/instances, restricting both rankings to remaining feature names.
    full_names, reduced_names = data[ARMS[0]][0], data[ARMS[1]][0]
    idx = [full_names.index(c) for c in reduced_names]
    agreement=[]
    for r in range(N_RUNS):
        A,B=attrs[ARMS[0]][r][:,idx],attrs[ARMS[1]][r]
        for k in STAB_K:
            agreement.append({"Run":r+1,"Metric":f"Jaccard top-{k} (retained features)",
                              "Value":nanmean(jaccard_topk(A,B,k))})
        agreement.append({"Run":r+1,"Metric":"Spearman |SHAP| ranks (retained features)",
                          "Value":nanmean(spearman_rows(A,B))})
    atomic_csv(out/"shap_cross_arm_agreement.csv",pd.DataFrame(agreement))
    atomic_json(done,{"complete":True,"explained_instances":len(keep),
                      "explained_classes":int(len(np.unique(cidx))),
                      "full_removed_feature_attribution_share":float(a_share(imp))})


def a_share(imp):
    return imp.loc[(imp.Arm == ARMS[0]) & imp.Feature.isin(REMOVE),"Attribution share"].sum()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path",default=DATA_PATH,type=Path)
    parser.add_argument("--output",type=Path,
                        default=Path(__file__).resolve().parent/"results_edge_tcp_ablation")
    parser.add_argument("--phase",choices=("all","cv","shap"),default="all")
    parser.add_argument("--max-fold",type=int,choices=range(1,11),default=10,
                        help="Stop CV after fold N; does not change the original ten folds.")
    args=parser.parse_args()
    out=args.output.resolve()
    if out.name in {"results_edge_strategies","results_xai_edge","results_edge_confusion","results_edge_text_sensitivity","results_extra_methods_edge"}:
        raise ValueError("Do not use an original results folder.")
    out.mkdir(parents=True,exist_ok=True)
    manifest={"protocol":"edge-tcp-ablation-v1","data_sha256":sha_file(args.data_path),
              "script_sha256":sha_file(__file__),"removed":list(REMOVE),"arms":list(ARMS),
              "models":list(MODELS),"strategies":list(STRATEGIES),"cv_seed":CV_SEED,"folds":N_FOLDS,
              "shap_seed":SEED,"shap_runs":N_RUNS,"shap_pool_cap":MAX_TRAIN_PER_CLASS,
              "versions":{n:importlib.metadata.version(n) for n in
                 ("numpy","pandas","scipy","scikit-learn","xgboost","imbalanced-learn","shap")}}
    mp=out/"run_manifest.json"
    if mp.exists():
        if json.loads(mp.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Manifest mismatch: use new output folder to avoid mixing runs.")
    else:
        if any(out.iterdir()):
            raise RuntimeError("Output folder is nonempty and has no manifest; use a new folder.")
        atomic_json(mp,manifest)
    X,y,classes,info=load_edge(args.data_path)
    if len(y)!=152196 or len(classes)!=15:
        raise ValueError(f"Expected original Edge data: 152196 cleaned rows and 15 classes; got {len(y)}, {len(classes)}.")
    atomic_json(out/"data_info.json",info)
    print(f"Rows {len(y):,}; classes {len(classes)}; features {X.shape[1]} -> {X.shape[1]-len(REMOVE)}",flush=True)
    print("Removed:", ", ".join(REMOVE), flush=True)
    if args.phase in ("all","cv"):
        cv_phase(X,y,classes,out,args.max_fold)
    if args.phase in ("all","shap"):
        shap_phase(X,y,classes,out)
    print("Results:",out,flush=True)

if __name__ == "__main__":
    main()
