"""Round 2 optimization & ablation study for Learning Radar — Member 2.

Keeps ALL Round 1 outputs intact and logs all new runs separately into:
  - evidence/TV2/tuning/tuning_round2_results.csv
  - evidence/TV2/diagnostics/feature_ablation_results.csv
  - evidence/TV2/diagnostics/calibration_check.csv
  - evidence/TV2/diagnostics/multiseed_round2_results.csv
  - evidence/TV2/metrics/optimization_comparison.csv
  - evidence/TV2/metadata/optimization_round2_metadata.json
  - evidence/TV2/predictions/rf_mt_v2_predictions.csv
  - evidence/TV2/models/rf_multitask_v2.joblib
  - report/TV2/charts/optimization_comparison.png

Selection discipline: ALL choices (hyperparameters, threshold) are made strictly
on Validation (2014B). Test (2014J) is evaluated ONLY after selection.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from multitask_tree import MultiTaskRandomForest

BASE_DIR = Path(__file__).resolve().parents[1]
TV1_DIR = BASE_DIR / "evidence" / "TV1"
TV2_DIR = BASE_DIR / "evidence" / "TV2"
MODELS_DIR = TV2_DIR / "models"
REPORT_DIR = BASE_DIR / "docs" / "report" / "TV2" / "charts"

KEYS = ["code_module", "code_presentation", "id_student"]
BASE_FEATURES = ["active_days", "total_clicks", "clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4"]
MAIN_SEED = 42
MULTI_SEEDS = [0, 1, 2, 42, 100]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def best_f1_threshold(y_true: np.ndarray, p_fail: np.ndarray) -> Tuple[float, float]:
    prec, rec, thr = precision_recall_curve(y_true, p_fail)
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-15)
    idx = int(np.argmax(f1[:-1]))
    return float(thr[idx]), float(f1[idx])


def smooth_f1_threshold(y_true: np.ndarray, p_fail: np.ndarray, window: int = 5) -> float:
    """Slightly smoothed max-F1 threshold on Validation to reduce single-point noise."""
    prec, rec, thr = precision_recall_curve(y_true, p_fail)
    f1 = (2.0 * prec * rec / np.maximum(prec + rec, 1e-15))[:-1]
    if len(f1) < window:
        return float(thr[int(np.argmax(f1))])
    kernel = np.ones(window) / window
    f1_smooth = np.convolve(f1, kernel, mode="same")
    return float(thr[int(np.argmax(f1_smooth))])


def compute_metrics(y_clf: np.ndarray, p_fail: np.ndarray, y_reg: np.ndarray, pred_score: np.ndarray, thr: float) -> Dict[str, float]:
    pf = (p_fail >= thr).astype(int)
    p_clip = np.clip(p_fail, 1e-7, 1.0 - 1e-7)
    cm = confusion_matrix(y_clf, pf, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "n": int(len(y_clf)),
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_clf, pf)),
        "precision": float(precision_score(y_clf, pf, zero_division=0)),
        "recall": float(recall_score(y_clf, pf, zero_division=0)),
        "f1": float(f1_score(y_clf, pf, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_clf, p_fail)),
        "pr_auc": float(average_precision_score(y_clf, p_fail)),
        "brier": float(brier_score_loss(y_clf, p_clip)),
        "log_loss": float(log_loss(y_clf, p_clip)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "mae": float(mean_absolute_error(y_reg, pred_score)),
        "rmse": float(np.sqrt(mean_squared_error(y_reg, pred_score))),
        "r2": float(r2_score(y_reg, pred_score)),
    }


def add_derived_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Leak-free derived features computed solely from the 6 week 1-4 columns."""
    out = df.copy()
    w = out[["clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4"]].to_numpy(float)
    total = np.maximum(out["total_clicks"].to_numpy(float), 1.0)
    active = np.maximum(out["active_days"].to_numpy(float), 1.0)

    out["clicks_per_active_day"] = np.where(out["active_days"] > 0, out["total_clicks"] / active, 0.0)
    out["late_minus_early"] = (out["clicks_w3"] + out["clicks_w4"]) - (out["clicks_w1"] + out["clicks_w2"])
    out["w4_share"] = np.where(out["total_clicks"] > 0, out["clicks_w4"] / total, 0.0)
    out["w12_share"] = np.where(out["total_clicks"] > 0, (out["clicks_w1"] + out["clicks_w2"]) / total, 0.0)
    out["weekly_std"] = w.std(axis=1)
    out["zero_weeks"] = (w == 0).sum(axis=1)
    out["log_total_clicks"] = np.log1p(out["total_clicks"].to_numpy(float))

    derived = [
        "clicks_per_active_day", "late_minus_early", "w4_share",
        "w12_share", "weekly_std", "zero_weeks", "log_total_clicks",
    ]
    return out, BASE_FEATURES + derived


def main() -> None:
    for folder in ("metrics", "predictions", "tuning", "diagnostics", "metadata", "models"):
        (TV2_DIR / folder).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BASE_DIR / "data" / "processed" / "features_labels.csv")
    train_df = df.query("split == 'Train'").reset_index(drop=True)
    val_df = df.query("split == 'Validation'").reset_index(drop=True)
    test_df = df.query("split == 'Test'").reset_index(drop=True)

    X_tr = train_df[BASE_FEATURES].to_numpy(float)
    yc_tr = train_df["fail"].to_numpy(float)
    yr_tr = train_df["score"].to_numpy(float)
    X_va = val_df[BASE_FEATURES].to_numpy(float)
    yc_va = val_df["fail"].to_numpy(float)
    yr_va = val_df["score"].to_numpy(float)
    X_te = test_df[BASE_FEATURES].to_numpy(float)
    yc_te = test_df["fail"].to_numpy(float)
    yr_te = test_df["score"].to_numpy(float)

    # 1. Round 2 structured hyperparameter search (same 6 features, fair comparison!)
    search_space = []
    # Stage A: focused grid over depth, min_samples_leaf, max_features, class_weight, n_estimators
    for trees in [60, 100, 150]:
        for depth in [3, 4, 5, 6]:
            for min_leaf in [5, 10, 15, 25]:
                for mf in [2, 3, 4]:
                    search_space.append((trees, depth, min_leaf, mf, None, 0.5, 0.5))
    # Stage B: targeted class_weight="balanced" and (w_clf, w_reg) checks around strong region
    for depth in [3, 4, 5]:
        for min_leaf in [10, 15, 20]:
            search_space.append((100, depth, min_leaf, 3, "balanced", 0.5, 0.5))
            search_space.append((100, depth, min_leaf, 3, None, 0.7, 0.3))
            search_space.append((100, depth, min_leaf, 3, None, 0.8, 0.2))

    # Deduplicate search space just in case
    search_space = list(dict.fromkeys(search_space))
    print(f"Round 2 search: evaluating {len(search_space)} RF_multitask configs (6 base features)...")

    rows = []
    t_all0 = time.perf_counter()
    for idx, (trees, depth, min_leaf, mf, cw, wc, wr) in enumerate(search_space):
        t0 = time.perf_counter()
        rf = MultiTaskRandomForest(
            n_estimators=trees, max_depth=depth, min_samples_split=2,
            min_samples_leaf=min_leaf, max_features=mf, bootstrap=True,
            w_clf=wc, w_reg=wr, class_weight=cw, random_state=MAIN_SEED
        ).fit(X_tr, yc_tr, yr_tr)
        train_sec = time.perf_counter() - t0
        pv, sv = rf.predict(X_va)
        thr_val, _ = best_f1_threshold(yc_va, pv)
        mv = compute_metrics(yc_va, pv, yr_va, sv, thr_val)
        oob_ok = rf.oob_count_ > 0
        m_oob = compute_metrics(yc_tr[oob_ok], rf.oob_p_fail_[oob_ok], yr_tr[oob_ok], rf.oob_pred_score_[oob_ok], thr_val)
        rows.append({
            "config_id": idx,
            "n_estimators": trees,
            "max_depth": depth,
            "min_samples_leaf": min_leaf,
            "max_features": mf,
            "class_weight": "None" if cw is None else cw,
            "w_clf": wc,
            "w_reg": wr,
            "threshold_val": thr_val,
            "oob_f1": m_oob["f1"],
            "oob_pr_auc": m_oob["pr_auc"],
            "oob_mae": m_oob["mae"],
            "val_f1": mv["f1"],
            "val_precision": mv["precision"],
            "val_recall": mv["recall"],
            "val_pr_auc": mv["pr_auc"],
            "val_roc_auc": mv["roc_auc"],
            "val_brier": mv["brier"],
            "val_mae": mv["mae"],
            "val_rmse": mv["rmse"],
            "val_r2": mv["r2"],
            "train_time_sec": train_sec,
        })
    search_total_sec = time.perf_counter() - t_all0

    r2_df = pd.DataFrame(rows).sort_values(
        ["val_f1", "val_pr_auc", "val_mae"], ascending=[False, False, True]
    ).reset_index(drop=True)
    r2_df.to_csv(TV2_DIR / "tuning" / "tuning_round2_results.csv", index=False)

    # Also inspect top config by PR-AUC (threshold-free ranking metric!) strictly on Validation
    best_by_f1 = r2_df.iloc[0]
    best_by_prauc = r2_df.sort_values(["val_pr_auc", "val_mae"], ascending=[False, True]).iloc[0]

    # Pick winner strictly by Validation F1 (consistent with Learning_Radar.md)
    w = best_by_f1
    w_cw = None if w["class_weight"] == "None" else str(w["class_weight"])
    best_rf2 = MultiTaskRandomForest(
        n_estimators=int(w["n_estimators"]),
        max_depth=int(w["max_depth"]),
        min_samples_split=2,
        min_samples_leaf=int(w["min_samples_leaf"]),
        max_features=int(w["max_features"]),
        bootstrap=True,
        w_clf=float(w["w_clf"]),
        w_reg=float(w["w_reg"]),
        class_weight=w_cw,
        random_state=MAIN_SEED,
    ).fit(X_tr, yc_tr, yr_tr)

    # 2. Multi-seed stability check for Round 2 winner (and compare raw max-F1 thr vs smoothed thr vs OOB thr)
    ms_rows = []
    for sd in MULTI_SEEDS:
        rf_s = MultiTaskRandomForest(
            n_estimators=int(w["n_estimators"]), max_depth=int(w["max_depth"]),
            min_samples_leaf=int(w["min_samples_leaf"]), max_features=int(w["max_features"]),
            bootstrap=True, w_clf=float(w["w_clf"]), w_reg=float(w["w_reg"]),
            class_weight=w_cw, random_state=sd,
        ).fit(X_tr, yc_tr, yr_tr)
        pv, sv = rf_s.predict(X_va)
        pt, st = rf_s.predict(X_te)
        thr_raw, _ = best_f1_threshold(yc_va, pv)
        thr_smooth = smooth_f1_threshold(yc_va, pv, window=7)
        oob_ok = rf_s.oob_count_ > 0
        thr_oob, _ = best_f1_threshold(yc_tr[oob_ok], rf_s.oob_p_fail_[oob_ok])

        mv = compute_metrics(yc_va, pv, yr_va, sv, thr_raw)
        mt_raw = compute_metrics(yc_te, pt, yr_te, st, thr_raw)
        mt_sm = compute_metrics(yc_te, pt, yr_te, st, thr_smooth)
        mt_oob = compute_metrics(yc_te, pt, yr_te, st, thr_oob)
        ms_rows.append({
            "seed": sd,
            "thr_val_raw": thr_raw, "thr_val_smooth": thr_smooth, "thr_oob": thr_oob,
            "val_f1": mv["f1"], "val_pr_auc": mv["pr_auc"], "val_mae": mv["mae"],
            "test_f1_raw": mt_raw["f1"], "test_recall_raw": mt_raw["recall"],
            "test_f1_smooth": mt_sm["f1"], "test_recall_smooth": mt_sm["recall"],
            "test_f1_oob": mt_oob["f1"], "test_recall_oob": mt_oob["recall"],
            "test_pr_auc": mt_raw["pr_auc"], "test_roc_auc": mt_raw["roc_auc"],
            "test_mae": mt_raw["mae"], "test_rmse": mt_raw["rmse"], "test_r2": mt_raw["r2"],
        })
    ms_df = pd.DataFrame(ms_rows)
    mean_r = {"seed": "mean", **{c: float(ms_df[c].mean()) for c in ms_df.columns[1:]}}
    std_r = {"seed": "std", **{c: float(ms_df[c].std(ddof=1)) for c in ms_df.columns[1:]}}
    pd.concat([ms_df, pd.DataFrame([mean_r, std_r])], ignore_index=True).to_csv(
        TV2_DIR / "diagnostics" / "multiseed_round2_results.csv", index=False
    )

    # 3. Also test Round 2 winner selected by Validation PR-AUC (separate comparison row)
    wp = best_by_prauc
    wp_cw = None if wp["class_weight"] == "None" else str(wp["class_weight"])
    rf_prauc = MultiTaskRandomForest(
        n_estimators=int(wp["n_estimators"]), max_depth=int(wp["max_depth"]),
        min_samples_leaf=int(wp["min_samples_leaf"]), max_features=int(wp["max_features"]),
        bootstrap=True, w_clf=float(wp["w_clf"]), w_reg=float(wp["w_reg"]),
        class_weight=wp_cw, random_state=MAIN_SEED,
    ).fit(X_tr, yc_tr, yr_tr)
    pvp, svp = rf_prauc.predict(X_va)
    thrp, _ = best_f1_threshold(yc_va, pvp)
    ptp, stp = rf_prauc.predict(X_te)
    m_prauc_val = compute_metrics(yc_va, pvp, yr_va, svp, thrp)
    m_prauc_test = compute_metrics(yc_te, ptp, yr_te, stp, thrp)

    # 4. Feature engineering ablation (clearly separated from fair 6-feature comparison!)
    df_fe, ALL_FEATURES = add_derived_features(df)
    tr_fe = df_fe.query("split == 'Train'").reset_index(drop=True)
    va_fe = df_fe.query("split == 'Validation'").reset_index(drop=True)
    te_fe = df_fe.query("split == 'Test'").reset_index(drop=True)

    fe_rows = []
    for label, feat_cols in [
        ("6 đặc trưng gốc (TV1)", BASE_FEATURES),
        ("6 gốc + clicks_per_active_day", BASE_FEATURES + ["clicks_per_active_day"]),
        ("6 gốc + late_minus_early + w4_share", BASE_FEATURES + ["late_minus_early", "w4_share"]),
        ("6 gốc + weekly_std + zero_weeks", BASE_FEATURES + ["weekly_std", "zero_weeks"]),
        ("6 gốc + toàn bộ 7 đặc trưng dẫn xuất (13)", ALL_FEATURES),
    ]:
        rf_fe = MultiTaskRandomForest(
            n_estimators=int(w["n_estimators"]), max_depth=int(w["max_depth"]),
            min_samples_leaf=int(w["min_samples_leaf"]), max_features=max(2, int(np.sqrt(len(feat_cols)))),
            bootstrap=True, w_clf=float(w["w_clf"]), w_reg=float(w["w_reg"]),
            class_weight=w_cw, random_state=MAIN_SEED,
        ).fit(tr_fe[feat_cols].to_numpy(float), yc_tr, yr_tr)
        pv_f, sv_f = rf_fe.predict(va_fe[feat_cols].to_numpy(float))
        thr_f, _ = best_f1_threshold(yc_va, pv_f)
        mv_f = compute_metrics(yc_va, pv_f, yr_va, sv_f, thr_f)
        pt_f, st_f = rf_fe.predict(te_fe[feat_cols].to_numpy(float))
        mt_f = compute_metrics(yc_te, pt_f, yr_te, st_f, thr_f)
        fe_rows.append({
            "feature_set": label, "n_features": len(feat_cols), "threshold": thr_f,
            "val_f1": mv_f["f1"], "val_pr_auc": mv_f["pr_auc"], "val_mae": mv_f["mae"],
            "test_f1": mt_f["f1"], "test_recall": mt_f["recall"], "test_pr_auc": mt_f["pr_auc"],
            "test_roc_auc": mt_f["roc_auc"], "test_mae": mt_f["mae"], "test_rmse": mt_f["rmse"], "test_r2": mt_f["r2"],
        })
    fe_df = pd.DataFrame(fe_rows)
    fe_df.to_csv(TV2_DIR / "diagnostics" / "feature_ablation_results.csv", index=False)

    # 5. Probability calibration check (Platt / Sigmoid fitted strictly on Validation, evaluated on Test)
    pv2, sv2 = best_rf2.predict(X_va)
    pt2, st2 = best_rf2.predict(X_te)
    thr2, _ = best_f1_threshold(yc_va, pv2)
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(pv2.reshape(-1, 1), yc_va)
    pt2_cal = cal.predict_proba(pt2.reshape(-1, 1))[:, 1]
    pv2_cal = cal.predict_proba(pv2.reshape(-1, 1))[:, 1]
    thr2_cal, _ = best_f1_threshold(yc_va, pv2_cal)

    cal_df = pd.DataFrame([
        {
            "variant": "RF_v2_uncalibrated (Val thr)",
            "threshold": thr2,
            "test_brier": float(brier_score_loss(yc_te, np.clip(pt2, 1e-7, 1 - 1e-7))),
            "test_log_loss": float(log_loss(yc_te, np.clip(pt2, 1e-7, 1 - 1e-7))),
            "test_roc_auc": float(roc_auc_score(yc_te, pt2)),
            "test_pr_auc": float(average_precision_score(yc_te, pt2)),
            "test_f1": float(f1_score(yc_te, (pt2 >= thr2).astype(int))),
        },
        {
            "variant": "RF_v2_Platt_calibrated (fit Val)",
            "threshold": thr2_cal,
            "test_brier": float(brier_score_loss(yc_te, np.clip(pt2_cal, 1e-7, 1 - 1e-7))),
            "test_log_loss": float(log_loss(yc_te, np.clip(pt2_cal, 1e-7, 1 - 1e-7))),
            "test_roc_auc": float(roc_auc_score(yc_te, pt2_cal)),
            "test_pr_auc": float(average_precision_score(yc_te, pt2_cal)),
            "test_f1": float(f1_score(yc_te, (pt2_cal >= thr2_cal).astype(int))),
        },
    ])
    cal_df.to_csv(TV2_DIR / "diagnostics" / "calibration_check.csv", index=False)

    # 6. Save Round 2 predictions & joblib model
    non_train = df.loc[df["split"] != "Train", KEYS + ["split", "id_assessment"]].copy()
    pf_nt, sc_nt = best_rf2.predict(df.loc[non_train.index, BASE_FEATURES].to_numpy(float))
    non_train["p_fail"] = pf_nt
    non_train["pred_fail"] = (pf_nt >= thr2).astype(int)
    non_train["pred_score"] = sc_nt
    non_train.to_csv(TV2_DIR / "predictions" / "rf_mt_v2_predictions.csv", index=False)

    v2_joblib = MODELS_DIR / "rf_multitask_v2.joblib"
    joblib.dump(
        {
            "model": best_rf2,
            "features": BASE_FEATURES,
            "threshold": thr2,
            "gini_scale": best_rf2.gini_scale_,
            "mse_scale": best_rf2.mse_scale_,
            "params": best_rf2.get_params(),
        },
        v2_joblib,
    )

    # 7. Side-by-side comparison table: TV1 RF separate vs TV2 Round 1 vs TV2 Round 2 (F1 & PR-AUC)
    m_v1_sum = pd.read_csv(TV2_DIR / "metrics" / "metrics_summary.csv")
    tv1_va = m_v1_sum.query("model == 'RF_separate_TV1' and split == 'Validation'").iloc[0]
    tv1_te = m_v1_sum.query("model == 'RF_separate_TV1' and split == 'Test'").iloc[0]
    r1_va = m_v1_sum.query("model == 'RF_multitask' and split == 'Validation'").iloc[0]
    r1_te = m_v1_sum.query("model == 'RF_multitask' and split == 'Test'").iloc[0]
    m_r2_va = compute_metrics(yc_va, pv2, yr_va, sv2, thr2)
    m_r2_te = compute_metrics(yc_te, pt2, yr_te, st2, thr2)

    comp_df = pd.DataFrame([
        {"model": "RF_separate_TV1", "val_f1": tv1_va["f1"], "val_pr_auc": tv1_va["pr_auc"], "val_mae": tv1_va["mae"],
         "test_f1": tv1_te["f1"], "test_recall": tv1_te["recall"], "test_pr_auc": tv1_te["pr_auc"], "test_roc_auc": tv1_te["roc_auc"],
         "test_mae": tv1_te["mae"], "test_rmse": tv1_te["rmse"], "test_r2": tv1_te["r2"]},
        {"model": "RF_multitask_v1 (30,d4,leaf10,mf3)", "val_f1": r1_va["f1"], "val_pr_auc": r1_va["pr_auc"], "val_mae": r1_va["mae"],
         "test_f1": r1_te["f1"], "test_recall": r1_te["recall"], "test_pr_auc": r1_te["pr_auc"], "test_roc_auc": r1_te["roc_auc"],
         "test_mae": r1_te["mae"], "test_rmse": r1_te["rmse"], "test_r2": r1_te["r2"]},
        {"model": f"RF_multitask_v2_F1 ({int(w['n_estimators'])},d{int(w['max_depth'])},leaf{int(w['min_samples_leaf'])},mf{int(w['max_features'])},cw={w['class_weight']})",
         "val_f1": m_r2_va["f1"], "val_pr_auc": m_r2_va["pr_auc"], "val_mae": m_r2_va["mae"],
         "test_f1": m_r2_te["f1"], "test_recall": m_r2_te["recall"], "test_pr_auc": m_r2_te["pr_auc"], "test_roc_auc": m_r2_te["roc_auc"],
         "test_mae": m_r2_te["mae"], "test_rmse": m_r2_te["rmse"], "test_r2": m_r2_te["r2"]},
        {"model": f"RF_multitask_v2_PRAUC ({int(wp['n_estimators'])},d{int(wp['max_depth'])},leaf{int(wp['min_samples_leaf'])},mf{int(wp['max_features'])},cw={wp['class_weight']})",
         "val_f1": m_prauc_val["f1"], "val_pr_auc": m_prauc_val["pr_auc"], "val_mae": m_prauc_val["mae"],
         "test_f1": m_prauc_test["f1"], "test_recall": m_prauc_test["recall"], "test_pr_auc": m_prauc_test["pr_auc"], "test_roc_auc": m_prauc_test["roc_auc"],
         "test_mae": m_prauc_test["mae"], "test_rmse": m_prauc_test["rmse"], "test_r2": m_prauc_test["r2"]},
    ])
    comp_df.to_csv(TV2_DIR / "metrics" / "optimization_comparison.csv", index=False)

    # 8. Comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    short_names = ["TV1\nRF riêng", "TV2 v1\n(cơ bản)", "TV2 v2\n(chọn F1)", "TV2 v2\n(chọn PR-AUC)"]
    x = np.arange(len(short_names))
    colors = ["#6356ad", "#94a3b8", "#176778", "#df7326"]

    axes[0].bar(x, comp_df["test_f1"], color=colors)
    axes[0].set_xticks(x); axes[0].set_xticklabels(short_names, fontsize=8.5)
    axes[0].set_ylim(0, 0.48); axes[0].set_title("Test F1 (lớp fail)")
    for i, v in enumerate(comp_df["test_f1"]):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5)

    axes[1].bar(x, comp_df["test_pr_auc"], color=colors)
    axes[1].set_xticks(x); axes[1].set_xticklabels(short_names, fontsize=8.5)
    axes[1].set_ylim(0, 0.40); axes[1].set_title("Test PR-AUC (lớp fail)")
    for i, v in enumerate(comp_df["test_pr_auc"]):
        axes[1].text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5)

    axes[2].bar(x, comp_df["test_mae"], color=colors)
    axes[2].set_xticks(x); axes[2].set_xticklabels(short_names, fontsize=8.5)
    axes[2].set_ylim(8.5, 9.2); axes[2].set_title("Test MAE (điểm, thấp hơn tốt hơn)")
    for i, v in enumerate(comp_df["test_mae"]):
        axes[2].text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5)

    fig.suptitle("So sánh trước & sau tối ưu Round 2 (6 đặc trưng gốc)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(REPORT_DIR / "optimization_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 9. Metadata JSON
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_configs_evaluated": int(len(r2_df)),
        "total_search_time_sec": float(search_total_sec),
        "script_sha256": sha256_file(Path(__file__)),
        "selection_discipline": "strictly on Validation (2014B); Test evaluated only after selection",
        "winner_by_val_f1": {
            "params": best_rf2.get_params(),
            "threshold_val": float(thr2),
            "val_metrics": m_r2_va,
            "test_metrics": m_r2_te,
            "model_file": "models/rf_multitask_v2.joblib",
            "model_size_bytes": int(v2_joblib.stat().st_size),
        },
        "winner_by_val_prauc": {
            "params": rf_prauc.get_params(),
            "threshold_val": float(thrp),
            "val_metrics": m_prauc_val,
            "test_metrics": m_prauc_test,
        },
    }
    (TV2_DIR / "metadata" / "optimization_round2_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== OPTIMIZATION COMPARISON ===")
    print(comp_df.to_string(index=False))
    print("\n=== FEATURE ENGINEERING ABLATION ===")
    print(fe_df[["feature_set", "n_features", "val_f1", "val_pr_auc", "val_mae", "test_f1", "test_pr_auc", "test_mae", "test_r2"]].to_string(index=False))
    print("\n=== CALIBRATION CHECK ===")
    print(cal_df.to_string(index=False))
    print("\n=== MULTI-SEED ROUND 2 (mean ± std) ===")
    ms_out = pd.read_csv(TV2_DIR / "diagnostics" / "multiseed_round2_results.csv")
    print(ms_out.tail(2)[["seed", "test_f1_raw", "test_f1_smooth", "test_f1_oob", "test_pr_auc", "test_mae", "test_rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()
