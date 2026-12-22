# extra_methods.py -- Ensemble methods, threshold tuning and model combination for the imbalance study
#
# Adds, with the SAME data preparation, folds (stratified 10-fold, seed 42) and seeds as the main experiments:
#   * EasyEnsemble, BalancedBagging, RUSBoost            (imbalanced-learn ensemble classifiers)
#   * Threshold tuning of random forest and XGBoost      (per-class probability weights tuned for macro-F1)
#   * Soft voting of random forest + XGBoost             (average of the two probability vectors)
#   * Soft voting + threshold tuning
# The Baselines of random forest and XGBoost are recomputed in every fold, as a check against Tables 3 and 5
# and as the reference for the paired Wilcoxon tests (Holm-corrected).
#
# Threshold tuning: the training fold is split 80/20; models are fitted on the 80%, the class weights w_c are
# tuned on the 20% (coordinate ascent on macro-F1); the tuned weights are then applied to the probabilities of the
# models trained on the full training fold. The test fold is never used for tuning.
#
# Usage (put the file next to edge_strategies.py and cic_strategies.py; do not rename them):
#     python extra_methods.py edge        (default)
#     python extra_methods.py cic
# Finished folds are saved; if the run is interrupted, start it again and it resumes.
# ---------------------------------------------------------------------------------------------

import os
import sys
import glob
import time
import warnings

_args = sys.argv[1:]
sys.argv = sys.argv[:1]                      # the imported modules read sys.argv[1] themselves
DATASET = (_args[0].lower() if _args else "edge")
OVERRIDE = _args[1] if len(_args) > 1 else None   # optional path override (used for testing)

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, f1_score,
                             precision_recall_fscore_support)
from imblearn.ensemble import EasyEnsembleClassifier, BalancedBaggingClassifier, RUSBoostClassifier

import edge_strategies as ES
import cic_strategies as CS

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =========================================================
# CONFIG
# =========================================================
N_FOLDS = 10                                  # set to 2 for a quick sanity run
CV_SEED = 42
CHUNK = 250_000                               # rows per prediction chunk (keeps memory low on CICIoT2023)
VAL_FRACTION = 0.20
TUNING_PASSES = 3
TUNING_GRID = (0.25, 0.5, 0.7, 1.4, 2.0, 4.0)  # multiplicative changes tried for each class weight
TREE_DEPTH = 8        # depth of the AdaBoost base trees (fixed, not tuned); the library default is a depth-1 stump
ADA_ROUNDS_EASY = 20  # boosting rounds inside each EasyEnsemble bag (10 bags)
ADA_ROUNDS_RUS = 50   # boosting rounds of RUSBoost
RESULTS_PATH = f"results_extra_methods_{DATASET}/"
os.makedirs(RESULTS_PATH, exist_ok=True)
RARE = {"edge": ["Fingerprinting", "MITM"], "cic": ["Uploading_Attack", "Recon-PingSweep"]}[DATASET] \
    if DATASET in ("edge", "cic") else []

METHODS = [  # (strategy, model) in table order
    ("Baseline", "Random forest"), ("Baseline", "XGBoost"),
    ("Threshold tuning", "Random forest"), ("Threshold tuning", "XGBoost"),
    ("Soft voting", "RF + XGBoost"), ("Soft voting + threshold tuning", "RF + XGBoost"),
    ("EasyEnsemble", "AdaBoost bags (depth-8 trees)"), ("BalancedBagging", "Decision-tree bags"),
    ("RUSBoost", "AdaBoost (depth-8 trees)"),
    ("EasyEnsemble (library default)", "AdaBoost bags (stumps)"), ("RUSBoost (library default)", "AdaBoost (stumps)"),
]
REFERENCE = {("Threshold tuning", "Random forest"): ("Baseline", "Random forest"),
             ("Threshold tuning", "XGBoost"): ("Baseline", "XGBoost")}      # all others: XGBoost Baseline
DEFAULT_REF = ("Baseline", "XGBoost")
TESTED = ["Macro F1", "Balanced accuracy"]


# =========================================================
# DATA
# =========================================================
def load_edge():
    df = pd.read_csv(OVERRIDE or ES.DATA_PATH, low_memory=False)
    df = df.drop(columns=[c for c in ES.DROP_COLS + [ES.BINARY_LABEL_COL] if c in df.columns])
    df = df.dropna(subset=[ES.LABEL_COL]).reset_index(drop=True)
    df = df.drop_duplicates().reset_index(drop=True)
    feats = [c for c in df.columns if c != ES.LABEL_COL]
    df = df.drop(columns=[c for c in feats if df[c].nunique(dropna=False) <= 1])
    return df.drop(columns=[ES.LABEL_COL]), df[ES.LABEL_COL].astype(str)


def load_cic():
    if OVERRIDE:
        CS.DATA_FOLDER = OVERRIDE
    return CS.load_data()


def prepare_fold(X, y, tr, te, seed):
    """Same preprocessing (and, for CICIoT2023, the same 20,000-per-class cap) as the main experiments."""
    if DATASET == "edge":
        X_tr, X_te, _ = ES.preprocess_features(X.iloc[tr], X.iloc[te])
        y_tr = y[tr]
    else:
        cap = CS.cap_indices(tr, y, CS.MAX_TRAIN_SAMPLES_PER_CLASS, seed)
        X_tr, X_te, _ = CS.preprocess_features(X.iloc[cap], X.iloc[te])
        y_tr = y[cap]
    return X_tr.values.astype(float), X_te.values.astype(float), y_tr, y[te]


# =========================================================
# THRESHOLD TUNING
# =========================================================
def macro_f1_fast(y_true, y_pred, K):
    cm = np.bincount(y_true * K + y_pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    denom = (cm.sum(0) + cm.sum(1)).astype(float)          # 2*tp + fp + fn
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def tune_weights(P, y, K):
    """Coordinate ascent on per-class probability weights; maximises macro-F1 on the validation part."""
    w = np.ones(K)
    best = macro_f1_fast(y, np.argmax(P * w, 1), K)
    for _ in range(TUNING_PASSES):
        for c in range(K):
            cur, keep = w[c], w[c]
            for m in TUNING_GRID:
                w[c] = cur * m
                s = macro_f1_fast(y, np.argmax(P * w, 1), K)
                if s > best + 1e-9:
                    best, keep = s, w[c]
            w[c] = keep
    return w, best


# =========================================================
# ONE FOLD
# =========================================================
def run_fold(fold, X, y, K, class_names, tr, te):
    seed = CV_SEED + fold
    Xtr, Xte, ytr, yte = prepare_fold(X, y, tr, te, seed)
    t0 = time.time()

    rf = ES.fit_model("RandomForest", Xtr, ytr, seed, False)
    xgb = ES.fit_model("XGBoost", Xtr, ytr, seed, False)
    assert np.array_equal(rf.classes_, np.arange(K)) and np.array_equal(xgb.classes_, np.arange(K))
    print(f"  fold {fold}: baseline models fitted ({(time.time() - t0) / 60:.1f} min)")

    # validation split for the class weights
    fi, vi = train_test_split(np.arange(len(ytr)), test_size=VAL_FRACTION, stratify=ytr, random_state=seed)
    rf80 = ES.fit_model("RandomForest", Xtr[fi], ytr[fi], seed, False)
    xgb80 = ES.fit_model("XGBoost", Xtr[fi], ytr[fi], seed, False)
    Pv_rf, Pv_x = rf80.predict_proba(Xtr[vi]), xgb80.predict_proba(Xtr[vi])
    w_rf, s_rf = tune_weights(Pv_rf, ytr[vi], K)
    w_x, s_x = tune_weights(Pv_x, ytr[vi], K)
    w_v, s_v = tune_weights((Pv_rf + Pv_x) / 2, ytr[vi], K)
    print(f"  fold {fold}: weights tuned; validation macro-F1 -> RF {s_rf:.4f}, XGB {s_x:.4f}, vote {s_v:.4f} "
          f"({(time.time() - t0) / 60:.1f} min)")
    del rf80, xgb80

    ens = {}
    def tree():
        return DecisionTreeClassifier(max_depth=TREE_DEPTH, random_state=seed)
    ctors = (
        ("EasyEnsemble", lambda: EasyEnsembleClassifier(
            n_estimators=10, estimator=AdaBoostClassifier(estimator=tree(), n_estimators=ADA_ROUNDS_EASY, random_state=seed),
            random_state=seed, n_jobs=-1)),
        ("BalancedBagging", lambda: BalancedBaggingClassifier(n_estimators=10, random_state=seed, n_jobs=-1)),
        ("RUSBoost", lambda: RUSBoostClassifier(estimator=tree(), n_estimators=ADA_ROUNDS_RUS, random_state=seed)),
        ("EasyEnsemble (library default)", lambda: EasyEnsembleClassifier(n_estimators=10, random_state=seed, n_jobs=-1)),
        ("RUSBoost (library default)", lambda: RUSBoostClassifier(n_estimators=50, random_state=seed)),
    )
    for name, ctor in ctors:
        try:
            ens[name] = ctor().fit(Xtr, ytr)
        except Exception as e:
            print(f"  WARNING fold {fold} | {name} failed: {type(e).__name__}: {e}")
    print(f"  fold {fold}: ensembles fitted ({(time.time() - t0) / 60:.1f} min)")

    # predictions on the test fold, in chunks
    keys = [m for m in METHODS if m[0] in ("Baseline", "Threshold tuning", "Soft voting", "Soft voting + threshold tuning") or m[0] in ens]
    preds = {m: [] for m in keys}
    for s in range(0, len(Xte), CHUNK):
        Xc = Xte[s:s + CHUNK]
        pr, px = rf.predict_proba(Xc), xgb.predict_proba(Xc)
        pv = (pr + px) / 2
        preds[("Baseline", "Random forest")].append(pr.argmax(1))
        preds[("Baseline", "XGBoost")].append(px.argmax(1))
        preds[("Threshold tuning", "Random forest")].append((pr * w_rf).argmax(1))
        preds[("Threshold tuning", "XGBoost")].append((px * w_x).argmax(1))
        preds[("Soft voting", "RF + XGBoost")].append(pv.argmax(1))
        preds[("Soft voting + threshold tuning", "RF + XGBoost")].append((pv * w_v).argmax(1))
        for name, model in ens.items():
            preds[[m for m in METHODS if m[0] == name][0]].append(model.predict(Xc))

    rows, pc_rows = [], []
    for (strategy, model), chunks in preds.items():
        yp = np.concatenate(chunks).astype(int)
        rows.append({"Fold": fold, "Strategy": strategy, "Model": model,
                     "Accuracy": accuracy_score(yte, yp), "Balanced accuracy": balanced_accuracy_score(yte, yp),
                     "Macro precision": precision_score(yte, yp, average="macro", zero_division=0),
                     "Macro F1": f1_score(yte, yp, average="macro", zero_division=0)})
        _, _, f1c, _ = precision_recall_fscore_support(yte, yp, labels=np.arange(K), zero_division=0)
        for ci, cn in enumerate(class_names):
            pc_rows.append({"Fold": fold, "Strategy": strategy, "Model": model, "Class": cn, "F1": f1c[ci]})
        print(f"  fold {fold} | {strategy:<30} | {model:<20} | Macro F1 {rows[-1]['Macro F1']:.4f}")
    return rows, pc_rows


# =========================================================
# AGGREGATION
# =========================================================
def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def aggregate():
    rf_ = sorted(glob.glob(os.path.join(RESULTS_PATH, "fold_*_results.csv")))
    pf_ = sorted(glob.glob(os.path.join(RESULTS_PATH, "fold_*_perclass.csv")))
    if not rf_:
        print("No finished folds yet."); return
    res = pd.concat([pd.read_csv(f) for f in rf_], ignore_index=True)
    pc = pd.concat([pd.read_csv(f) for f in pf_], ignore_index=True)
    res.to_csv(os.path.join(RESULTS_PATH, "all_results.csv"), index=False)
    pc.groupby(["Strategy", "Model", "Class"])["F1"].mean().reset_index().to_csv(
        os.path.join(RESULTS_PATH, "per_class_f1_mean.csv"), index=False)
    mets = ["Accuracy", "Balanced accuracy", "Macro precision", "Macro F1"]
    agg = res.groupby(["Strategy", "Model"])[mets].agg(["mean", "std"])
    agg.columns = [f"{m} {s}" for m, s in agg.columns]
    agg = agg.reset_index(); agg["Folds"] = res.groupby(["Strategy", "Model"]).size().values
    order = {m: i for i, m in enumerate(METHODS)}
    agg["o"] = [order.get((a, b), 99) for a, b in zip(agg["Strategy"], agg["Model"])]
    agg.sort_values("o").drop(columns="o").to_csv(os.path.join(RESULTS_PATH, "summary_mean_std.csv"), index=False)

    rows = []
    for (strategy, model) in METHODS:
        if (strategy, model) == DEFAULT_REF or (strategy, model) == ("Baseline", "Random forest") or "(library default)" in strategy:
            continue
        ref = REFERENCE.get((strategy, model), DEFAULT_REF)
        a = res[(res["Strategy"] == strategy) & (res["Model"] == model)].set_index("Fold")
        b = res[(res["Strategy"] == ref[0]) & (res["Model"] == ref[1])].set_index("Fold")
        ix = a.index.intersection(b.index)
        if len(ix) < 3:
            continue
        for m in TESTED:
            try:
                p = wilcoxon(a.loc[ix, m].values, b.loc[ix, m].values)[1]
            except ValueError:
                p = 1.0
            rows.append({"Strategy": strategy, "Model": model, "Reference": f"{ref[0]} / {ref[1]}", "Metric": m,
                         "Folds": len(ix), "Mean diff": float((a.loc[ix, m] - b.loc[ix, m]).mean()), "p-value": p})
    tests = pd.DataFrame(rows)
    if len(tests):
        tests["p-value (Holm)"] = np.nan
        for m in TESTED:
            idx = tests.index[tests["Metric"] == m]
            tests.loc[idx, "p-value (Holm)"] = holm(tests.loc[idx, "p-value"].values)
        tests["Significant (Holm < 0.05)"] = tests["p-value (Holm)"] < 0.05
    tests.to_csv(os.path.join(RESULTS_PATH, "wilcoxon_vs_reference.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"\n######## RESULTS ({DATASET}) over {res['Fold'].nunique()} finished fold(s) ########")
    show = agg.copy(); show["o"] = [order.get((a, b), 99) for a, b in zip(show["Strategy"], show["Model"])]
    show = show.sort_values("o")
    print(show[["Strategy", "Model", "Folds", "Accuracy mean", "Balanced accuracy mean", "Macro precision mean",
                "Macro F1 mean", "Macro F1 std"]].round(4).to_string(index=False))
    rare = [c for c in RARE if c in set(pc["Class"])]
    if rare:
        print("\n---- F1 of the rarest classes (mean over folds) ----")
        r = pc[pc["Class"].isin(rare)].groupby(["Strategy", "Model", "Class"])["F1"].mean().unstack("Class")
        r["o"] = [order.get(i, 99) for i in r.index]
        print(r.sort_values("o").drop(columns="o").round(3).to_string())
    print("\n---- Paired Wilcoxon tests against the reference (Holm over all rows per metric) ----")
    print(tests.round(5).to_string(index=False) if len(tests) else "(not enough folds)")


# =========================================================
# MAIN
# =========================================================
def main():
    if DATASET not in ("edge", "cic"):
        raise SystemExit("First argument must be 'edge' or 'cic'")
    print(f"Dataset: {DATASET} | folds: {N_FOLDS} | results: {RESULTS_PATH}")
    X, y_raw = load_edge() if DATASET == "edge" else load_cic()
    le = LabelEncoder(); y = le.fit_transform(y_raw)
    class_names = list(le.classes_); K = len(class_names)
    print(f"Records: {len(y)} | features: {X.shape[1]} | classes: {K}")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    t0 = time.time()
    for fold, (tr, te) in enumerate(skf.split(np.zeros((len(y), 1)), y), start=1):
        fr = os.path.join(RESULTS_PATH, f"fold_{fold:02d}_results.csv")
        fp = os.path.join(RESULTS_PATH, f"fold_{fold:02d}_perclass.csv")
        if os.path.exists(fr) and os.path.exists(fp):
            print(f"Fold {fold}/{N_FOLDS}: already finished, skipping"); continue
        rows, pc_rows = run_fold(fold, X, y, K, class_names, tr, te)
        pd.DataFrame(pc_rows).to_csv(fp, index=False)
        pd.DataFrame(rows).to_csv(fr, index=False)              # written last = "fold finished" marker
        print(f"Fold {fold}/{N_FOLDS} done | elapsed {(time.time() - t0) / 60:.1f} min")
    aggregate()
    print("\nFinished. Files saved in:", RESULTS_PATH)


if __name__ == "__main__":
    main()
