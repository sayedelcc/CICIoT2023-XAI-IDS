"""CICIoT2023 cap sensitivity: 20,000 vs 50,000 training rows/class.
Derived from cic_strategies.py in the supplied CICIoT2023-XAI-IDS-main.zip.
Standalone script; no import from the original project is needed.
Run with the project's existing Python environment and pinned requirements.
"""
import argparse
import gc
import glob
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, precision_recall_fscore_support
)
from xgboost import XGBClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from scipy.stats import wilcoxon

DATA_FOLDER = r"C:\Users\Administrator\OneDrive\Desktop\archive"
CAPS = (20000, 50000)
N_FOLDS = 10
CV_SEED = 42
SAMPLE_NROWS = 100000
STRATEGIES = ("Baseline", "ClassWeight", "RandomOverSampler", "SMOTE")
MODELS = ("RandomForest", "XGBoost")
METRICS = ("Accuracy", "Balanced Accuracy", "Macro Precision", "Macro Recall",
           "Macro F1", "Weighted F1")

def find_label_column(df):
    for c in df.columns:
        if c.lower() in ['label', 'labels', 'class', 'attack', 'type', 'category']:
            return c
    return df.columns[-1]

def preprocess_features(X_train, X_test):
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


def cap_indices(train_idx, y, max_per_class, seed):
    """Pick at most max_per_class training rows per class (indices only -> low memory)."""
    rng = np.random.default_rng(seed)
    y_tr = y[train_idx]
    chosen = []
    for c in np.sort(np.unique(y_tr)):
        ci = train_idx[y_tr == c]
        if len(ci) > max_per_class:
            ci = rng.choice(ci, size=max_per_class, replace=False)
        chosen.append(ci)
    chosen = np.concatenate(chosen)
    rng.shuffle(chosen)
    return chosen


# =========================================================
# RESAMPLING / MODELS / EVALUATION
# =========================================================

def resample(strategy, X, y, seed, cat_idx):
    if strategy == "RandomOverSampler":
        sampler = RandomOverSampler(random_state=seed)
    elif strategy == "SMOTE":
        sampler = SMOTE(random_state=seed, k_neighbors=5)
    else:
        raise ValueError(strategy)
    Xr, yr = sampler.fit_resample(X, y)
    for i in cat_idx:
        lo, hi = X[:, i].min(), X[:, i].max()
        Xr[:, i] = np.clip(np.rint(Xr[:, i]), lo, hi)
    return Xr, yr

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
    # Same predictions/metrics, but bound RF probability working memory.
    y_pred = np.concatenate([model.predict(X_test[i:i + 50000])
                             for i in range(0, len(y_test), 50000)])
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


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path, df):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_data_disk(files, temp_dir):
    """Same CSV order, first 100k/file, label cleanup, no deduplication.
    Disk backing avoids keeping 16.9M x 46 float64 features in RAM.
    Only numeric CIC features are accepted; unexpected schemas fail explicitly.
    Dtypes are restored on selection to match the original pandas concatenation.
    """
    n_max = len(files) * SAMPLE_NROWS
    matrix = None
    cols = None
    label_col = None
    dtypes = None
    label_map = {}
    codes = np.empty(n_max, dtype=np.int32)
    pos = 0
    try:
        for i, path in enumerate(files, 1):
            df = pd.read_csv(path, nrows=SAMPLE_NROWS)
            current_label = find_label_column(df)
            df = df.dropna(subset=[current_label]).reset_index(drop=True)
            features = df.drop(columns=[current_label])
            if matrix is None:
                cols = list(features.columns)
                label_col = current_label
                dtypes = list(features.dtypes)
                matrix = np.memmap(
                    Path(temp_dir) / "features.dat", dtype=np.float64,
                    mode="w+", shape=(n_max, len(cols)))
            if current_label != label_col or list(features.columns) != cols:
                raise ValueError(f"Unexpected column schema: {path}")
            for j, c in enumerate(cols):
                a = features[c].to_numpy()
                if a.dtype.kind not in "iuf" or a.dtype.itemsize > 8:
                    raise ValueError(f"Non-numeric or unsupported feature {c}: {path}")
                if a.dtype.kind in "iu" and (np.max(a, initial=0) > 2**53
                                            or np.min(a, initial=0) < -2**53):
                    raise ValueError(f"Integer precision cannot be preserved: {c}")
                dtypes[j] = np.result_type(dtypes[j], a.dtype)
                matrix[pos:pos + len(df), j] = a
            raw = df[current_label].astype(str).apply(
                lambda x: 'BENIGN' if x.strip().lower() in
                ['benign', 'normal', 'normal traffic'] else x.strip())
            local, unique = pd.factorize(raw, sort=False)
            mapping = []
            for name in unique:
                if name not in label_map:
                    label_map[name] = len(label_map)
                mapping.append(label_map[name])
            codes[pos:pos + len(df)] = np.asarray(mapping, dtype=np.int32)[local]
            pos += len(df)
            if i % 20 == 0 or i == len(files):
                print(f"  Loaded {i}/{len(files)} files ({pos:,} rows)", flush=True)
        matrix.flush()
        class_names = sorted(label_map)
        remap = np.empty(len(class_names), dtype=np.int64)
        for idx, name in enumerate(class_names):
            remap[label_map[name]] = idx
        y = remap[codes[:pos]]
        return matrix, y, cols, dtypes, class_names
    except BaseException:
        if matrix is not None:
            matrix._mmap.close()
        raise


def take_frame(matrix, indices, cols, dtypes):
    # Gather rows in their original cap/CV order; keep original column dtypes.
    values = matrix[indices]
    frame = pd.DataFrame({c: values[:, j].astype(dtypes[j], copy=False)
                          for j, c in enumerate(cols)}, columns=cols)
    return frame


def checkpoint_path(out, fold, cap, strategy, name):
    return out / "checkpoints" / f"fold_{fold:02d}_cap_{cap}_{strategy}_{name}.json"


def read_checkpoint(path, identity):
    if not path.exists():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec["identity"] != identity:
        raise RuntimeError(f"Checkpoint identity mismatch: {path}")
    return rec


def summarize(out):
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted((out / "checkpoints").glob("*.json"))]
    if not records:
        return
    results = pd.DataFrame([r["result"] for r in records])
    pc = pd.DataFrame([row for r in records for row in r["per_class"]])
    keys = ["Cap", "Fold", "Strategy", "Model"]
    if results.duplicated(keys).any():
        raise RuntimeError("Duplicate result keys")
    results = results.sort_values(keys)
    atomic_csv(out / "all_results.csv", results)
    atomic_csv(out / "per_class_f1.csv", pc.sort_values(keys + ["Class"]))
    group = ["Cap", "Strategy", "Model"]
    agg = results.groupby(group)[list(METRICS)].agg(["mean", "std"])
    agg.columns = [f"{m} {stat}" for m, stat in agg.columns]
    agg["Folds"] = results.groupby(group).size()
    atomic_csv(out / "summary_mean_std.csv", agg.reset_index())
    atomic_csv(out / "per_class_f1_mean.csv",
               pc.groupby(group + ["Class"])["F1"].agg(["mean", "std", "count"])
               .reset_index().rename(columns={"count": "Folds"}))
    # Pair by fold and verify held-out index identity, not just fold number.
    pairkeys = ["Fold", "Strategy", "Model", "Test SHA256"]
    low = results[results.Cap == CAPS[0]]
    high = results[results.Cap == CAPS[1]]
    paired = low.merge(high, on=pairkeys, suffixes=("_20000", "_50000"),
                       validate="one_to_one")
    for m in METRICS:
        paired[f"{m} delta (50000-20000)"] = paired[f"{m}_50000"] - paired[f"{m}_20000"]
    atomic_csv(out / "paired_fold_differences.csv", paired)
    summary = []
    tests = []
    for (strategy, name), sub in paired.groupby(["Strategy", "Model"]):
        for m in METRICS:
            d = sub[f"{m} delta (50000-20000)"].to_numpy()
            summary.append({"Strategy": strategy, "Model": name, "Metric": m,
                            "Paired folds": len(d),
                            "Mean 20000 (paired)": sub[f"{m}_20000"].mean(),
                            "Mean 50000 (paired)": sub[f"{m}_50000"].mean(),
                            "Mean delta (50000-20000)": d.mean(),
                            "SD delta": d.std(ddof=1) if len(d) > 1 else np.nan})
            # Only report exploratory tests when all 10 paired folds exist.
            if len(d) == N_FOLDS and m in ("Macro F1", "Balanced Accuracy"):
                p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
                tests.append({"Strategy": strategy, "Model": name, "Metric": m,
                              "Paired folds": len(d), "Mean delta": d.mean(),
                              "p-value": p})
    atomic_csv(out / "paired_summary.csv", pd.DataFrame(summary, columns=[
        "Strategy", "Model", "Metric", "Paired folds", "Mean 20000 (paired)",
        "Mean 50000 (paired)", "Mean delta (50000-20000)", "SD delta"]))
    expected = len(CAPS) * N_FOLDS * len(STRATEGIES) * len(MODELS)
    complete = len(results) == expected
    if complete:
        t = pd.DataFrame(tests)
        t["p-value (Holm)"] = np.nan
        for m in ("Macro F1", "Balanced Accuracy"):
            idx = t.index[t.Metric == m]
            t.loc[idx, "p-value (Holm)"] = holm_adjust(t.loc[idx, "p-value"])
        t["Significant (Holm < 0.05)"] = t["p-value (Holm)"] < 0.05
        atomic_csv(out / "exploratory_cap_tests.csv", t)
    atomic_json(out / "progress.json", {"completed_runs": len(results),
                                      "expected_runs": expected, "complete": complete})
    print(f"Saved {len(results)}/{expected} model runs; complete={complete}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", default=DATA_FOLDER)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results_cic_capping_sensitivity")
    parser.add_argument("--max-fold", type=int, choices=range(1, N_FOLDS + 1),
                        default=N_FOLDS, help="Stop after this fold; still uses 10-fold CV.")
    parser.add_argument("--scratch", type=Path, default=None,
                        help="Optional existing folder for ~7 GB temporary memory-mapped data.")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.name == "results_cic_strategies" or (out / "fold_01_results.csv").exists():
        raise ValueError("Choose a new output folder, not the original results folder.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    # Original glob order (do not sort): row ordering determines historic CV splits.
    files = glob.glob(os.path.join(args.data_folder, "*.csv"))
    if len(files) != 169:
        raise ValueError(f"Expected 169 CSVs; found {len(files)} in {args.data_folder}")
    print("Fingerprinting ordered CSV files (may take a few minutes)...", flush=True)
    inputs = [{"name": Path(f).name, "size": Path(f).stat().st_size,
               "sha256": file_sha256(f)} for f in files]
    manifest = {
        "protocol": "cic-capping-v1", "caps": list(CAPS), "n_folds": N_FOLDS,
        "cv_seed": CV_SEED, "sample_nrows": SAMPLE_NROWS,
        "strategies": list(STRATEGIES), "models": list(MODELS),
        "script_sha256": file_sha256(__file__),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "imbalanced-learn")},
        "ordered_files": inputs,
    }
    manifest_path = out / "run_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Run manifest mismatch: source files/order, script or versions changed. "
                               "Use a new output folder; do not mix results.")
    else:
        if list((out / "checkpoints").glob("*.json")):
            raise RuntimeError("Existing checkpoints without a manifest; use a new output folder.")
        atomic_json(manifest_path, manifest)
    print("Loading CSVs into disk-backed temporary storage...", flush=True)
    with tempfile.TemporaryDirectory(prefix="cic_cap_", dir=args.scratch) as tmp:
        matrix, y, cols, dtypes, class_names = load_data_disk(files, tmp)
        try:
            if len(y) != 16900000 or len(class_names) != 34:
                raise ValueError(f"Unexpected dataset: {len(y):,} rows, {len(class_names)} classes")
            print(f"Data: {len(y):,} rows, {len(cols)} features, {len(class_names)} classes")
            data_info = {"rows": len(y), "features": cols,
                         "feature_dtypes": [str(t) for t in dtypes],
                         "classes": class_names, "label_order_sha256": array_hash(y)}
            info_path = out / "data_info.json"
            if info_path.exists() and json.loads(info_path.read_text(encoding="utf-8")) != data_info:
                raise RuntimeError("Dataset identity changed")
            atomic_json(info_path, data_info)
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
            start = time.time()
            for fold, (tr, te) in enumerate(skf.split(np.zeros((len(y), 1)), y), 1):
                if fold > args.max_fold:
                    break
                seed = CV_SEED + fold
                test_hash = array_hash(te)
                y_te = y[te]
                for cap in CAPS:
                    cap_idx = cap_indices(tr, y, cap, seed)
                    train_hash = array_hash(cap_idx)
                    identity = {"fold": fold, "cap": cap, "seed": seed,
                                "test_sha256": test_hash, "train_sha256": train_hash}
                    paths = {(s, n): checkpoint_path(out, fold, cap, s, n)
                             for s in STRATEGIES for n in MODELS}
                    pending = {(s, n) for (s, n), p in paths.items()
                               if read_checkpoint(p, {**identity, "strategy": s, "model": n}) is None}
                    if not pending:
                        print(f"Fold {fold} cap {cap}: already complete", flush=True)
                        del cap_idx
                        continue
                    # Identical cap-specific preprocessing fit on training only.
                    X_tr, X_te, cat_cols = preprocess_features(
                        take_frame(matrix, cap_idx, cols, dtypes),
                        take_frame(matrix, te, cols, dtypes))
                    cat_idx = [cols.index(c) for c in cat_cols]
                    Xtr_np = X_tr.values.astype(float)
                    Xte_np = X_te.values.astype(float)
                    y_tr = y[cap_idx]
                    del X_tr, X_te, cap_idx
                    gc.collect()
                    for strategy in STRATEGIES:
                        names = [n for n in MODELS if (strategy, n) in pending]
                        if not names:
                            continue
                        try:
                            if strategy in ("Baseline", "ClassWeight"):
                                Xfit, yfit = Xtr_np, y_tr
                            else:
                                Xfit, yfit = resample(strategy, Xtr_np, y_tr, seed, cat_idx)
                            for name in names:
                                t0 = time.time()
                                model = fit_model(name, Xfit, yfit, seed, strategy == "ClassWeight")
                                row, f1_pc = evaluate(model, Xte_np, y_te, len(class_names))
                                base = {"Cap": cap, "Fold": fold, "Strategy": strategy, "Model": name}
                                record = {
                                    "identity": {**identity, "strategy": strategy, "model": name},
                                    "result": {**base, "Seed": seed, "Train capped rows": len(y_tr),
                                               "Train fitted rows": len(yfit), "Test rows": len(y_te),
                                               "Train SHA256": train_hash, "Test SHA256": test_hash,
                                               **row, "Fit and eval seconds": time.time() - t0},
                                    "per_class": [{**base, "Class": c, "F1": float(f1_pc[j])}
                                                  for j, c in enumerate(class_names)]
                                }
                                atomic_json(paths[(strategy, name)], record)
                                del model
                                gc.collect()
                                print(f"Fold {fold}/{N_FOLDS} | cap {cap} | {strategy} | {name} | "
                                      f"Macro F1={row['Macro F1']:.4f}", flush=True)
                                summarize(out)
                            del Xfit, yfit
                            gc.collect()
                        except Exception as e:
                            with (out / "failures.txt").open("a", encoding="utf-8") as f:
                                f.write(f"Fold {fold}, cap {cap}, {strategy}: {type(e).__name__}: {e}\n")
                            raise
                    del Xtr_np, Xte_np, y_tr
                    gc.collect()
                print(f"Fold {fold} done | elapsed {(time.time()-start)/60:.1f} min", flush=True)
            summarize(out)
        finally:
            matrix._mmap.close()
            del matrix
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
