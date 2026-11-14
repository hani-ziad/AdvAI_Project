"""Training time and model size for every model in the main comparison (rubric: metric, time, size).

Main setting only: refit grade, Confluence Cloud left out, main label, time split, 25% and 50%.
Fit time is the median of 5 fits of the model that produces the Poor score. Size is the number
of tree nodes (forests, boosting) or stored numbers (SVM: support vectors x features + dual
coefficients). Timings depend on the machine; sizes do not.

    python -m advai.timing_and_size
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import advai
from advai.paper_features import R_COLS
from advai.run_experiments import OURS_NUMERIC, SEED
from advai.run_without_confluence_cloud import EXCLUDE, refit_labels
from phase2.data import LEGACY_NUMERIC
from phase2.models import feature_columns, make_classifier

warnings.filterwarnings("ignore")


def tree_nodes(est):
    if hasattr(est, "estimators_"):
        return int(sum(t.tree_.node_count for t in np.ravel(est.estimators_)))
    return int(sum(p.nodes.shape[0] for it in est._predictors for p in it))


def timed(fit, reps=5):
    ts, m = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        m = fit()
        ts.append(time.perf_counter() - t0)
    return m, float(np.median(ts))


def main():
    frame = pd.read_csv(advai.DATA / "early_warning_frame.csv", parse_dates=["start_date"])
    daily = pd.read_csv(advai.DATA / "burndown_daily.csv", parse_dates=["start_date"])
    kept = frame[frame["project"] != EXCLUDE].copy()
    labels, _ = refit_labels(daily)
    f = kept.drop(columns=["tag_main", "tag_pace"]).merge(labels, on="sprint_id")
    rows = []
    for cp in sorted(f["checkpoint"].unique()):
        g = f[f["checkpoint"] == cp]
        tr = g[g["split"] == "train"]
        y4 = tr["tag_main"].to_numpy()
        rows.append({"checkpoint": cp, "model": "% done so far (no learning)", "inputs": 1,
                     "fit_seconds": 0.0, "size": 0, "size_unit": "no parameters"})
        m, t = timed(lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)).fit(tr[R_COLS], y4))
        svc = m[-1]
        rows.append({"checkpoint": cp, "model": "Paper: SVM on R1-R11", "inputs": len(R_COLS), "fit_seconds": round(t, 3),
                     "size": int(svc.support_vectors_.size + svc.dual_coef_.size), "size_unit": "stored numbers"})
        for name, num, wp, label in [
            ("random_forest", LEGACY_NUMERIC, True, "Assignment 1 winner: RF, planning-time"),
            ("gradient_boosting", R_COLS, False, "GB on R1-R11 only (same algorithm, paper features)"),
            ("gradient_boosting", OURS_NUMERIC, True, "Mine: GB, all features"),
            ("random_forest", OURS_NUMERIC, True, "Mine: RF, all features")]:
            cols = feature_columns(num, wp)
            m, t = timed(lambda: make_classifier(name, num, wp).fit(tr[cols], (y4 == 0).astype(int)))
            est = m[-1] if hasattr(m, "__getitem__") else m
            rows.append({"checkpoint": cp, "model": label, "inputs": len(cols), "fit_seconds": round(t, 3),
                         "size": tree_nodes(est), "size_unit": "tree nodes"})
    out = pd.DataFrame(rows)
    out.to_csv(advai.RESULTS / "timing_and_size.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
