"""Round 3 optimization for Learning Radar — Member 2.

Two disciplined tracks (ALL selections strictly on Validation 2014B):
  - Track A (6 base features): fine-grained tuning around the Round 2 winning zone
    (n_estimators, max_depth, min_samples_leaf, max_features, max_samples, w_clf/w_reg)
    to stay 100% comparable with TV1's RF_separate_TV1.
  - Track B (Extended leak-free features <= day 27): separate experiment using
    derived engagement features, pre-course clicks (date < 0), vle.csv activity types
    (date in 0..27), and pre-course registration/attempt counts.

Keeps ALL Round 1 and Round 2 files untouched!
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
RAW_DIR = BASE_DIR / "data" / "oulad"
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


def best_f1_threshold(y_true: np.ndarray, p_fail: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, p_fail)
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-15)
    idx = int(np.argmax(f1[:-1]))
    return float(thr[idx])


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


def build_extended_features(fl_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Build leak-free extended features (all observable at or before day 27)."""
    out = fl_df.copy()

    # 1. Derived engagement ratios from the 6 base features
    w = out[["clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4"]].to_numpy(float)
    active = np.maximum(out["active_days"].to_numpy(float), 1.0)
    out["clicks_per_active_day"] = np.where(out["active_days"] > 0, out["total_clicks"] / active, 0.0)
    out["weekly_std"] = w.std(axis=1)
    out["zero_weeks"] = (w == 0).sum(axis=1)
    derived_cols = ["clicks_per_active_day", "weekly_std", "zero_weeks"]

    # 2. Pre-course clicks (date < 0) + vle.csv activity types (date in [0, 27])
    vle = pd.read_csv(RAW_DIR / "studentVle.csv") if False else None
    vle_meta = pd.read_csv(RAW_DIR / "vle.csv", usecols=["id_site", "code_module", "code_presentation", "activity_type"])
    vle_meta = vle_meta[vle_meta["code_module"] == "EEE"][["id_site", "activity_type"]].drop_duplicates()

    pre_parts, act_parts = [], []
    for chunk in pd.read_csv(RAW_DIR / "studentVle.csv", chunksize=400000):
        sub = chunk[chunk["code_module"] == "EEE"]
        if sub.empty:
            continue
        pre_sub = sub[sub["date"] < 0]
        if not pre_sub.empty:
            pre_parts.append(pre_sub.groupby(KEYS)["sum_click"].sum())
        win_sub = sub[sub["date"].between(0, 27)].merge(vle_meta, on="id_site", how="left")
        if not win_sub.empty:
            act_parts.append(win_sub.groupby(KEYS + ["activity_type"])["sum_click"].sum())

    pre_df = pd.concat(pre_parts).groupby(level=KEYS).sum().reset_index(name="pre_course_clicks")
    act_df = pd.concat(act_parts).groupby(level=KEYS + ["activity_type"]).sum().unstack(fill_value=0)
    act_df.columns = [f"act_{c}" for c in act_df.columns]
    act_cols = sorted(act_df.columns.tolist())
    act_df = act_df.reset_index()

    out = out.merge(pre_df, on=KEYS, how="left")
    out["pre_course_clicks"] = out["pre_course_clicks"].fillna(0).astype(int)
    out = out.merge(act_df, on=KEYS, how="left")
    for c in act_cols:
        out[c] = out[c].fillna(0).astype(int)
    # Count distinct activity types used in weeks 1-4
    out["n_activity_types"] = (out[act_cols].to_numpy() > 0).sum(axis=1)
    vle_type_cols = act_cols + ["n_activity_types"]

    # 3. Pre-course studentInfo / studentRegistration (NO date_unregistration!)
    info = pd.read_csv(
        RAW_DIR / "studentInfo.csv",
        usecols=KEYS + ["num_of_prev_attempts", "studied_credits"],
        na_values=["?"],
    ).drop_duplicates(KEYS)
    reg = pd.read_csv(
        RAW_DIR / "studentRegistration.csv",
        usecols=KEYS + ["date_registration"],
        na_values=["?"],
    ).drop_duplicates(KEYS)
    out = out.merge(info, on=KEYS, how="left").merge(reg, on=KEYS, how="left")
    # Impute any rare missing date_registration using Train median only
    tr_reg_med = float(out.loc[out["split"] == "Train", "date_registration"].median())
    out["date_registration"] = out["date_registration"].fillna(tr_reg_med)
    out["num_of_prev_attempts"] = out["num_of_prev_attempts"].fillna(0).astype(int)
    out["studied_credits"] = out["studied_credits"].fillna(float(out.loc[out["split"] == "Train", "studied_credits"].median()))
    meta_cols = ["num_of_prev_attempts", "studied_credits", "date_registration"]

    assert not out.isna().any().any(), f"Unexpected NaNs: {out.isna().sum()[out.isna().sum() > 0].to_dict()}"
    bundles = {
        "B0_base6": BASE_FEATURES,
        "B1_base6_plus_derived": BASE_FEATURES + derived_cols,
        "B2_base6_plus_precourse": BASE_FEATURES + ["pre_course_clicks"],
        "B3_base6_plus_vle_types": BASE_FEATURES + vle_type_cols,
        "B4_base6_plus_reg_meta": BASE_FEATURES + meta_cols,
        "B5_all_extended": BASE_FEATURES + derived_cols + ["pre_course_clicks"] + vle_type_cols + meta_cols,
        "B6_compact_top": BASE_FEATURES + ["clicks_per_active_day", "pre_course_clicks"] + meta_cols + ["act_oucontent", "act_forumng", "act_quiz", "act_resource", "n_activity_types"],
    }
    return out, bundles


def main() -> None:
    for folder in ("metrics", "predictions", "tuning", "diagnostics", "metadata", "models"):
        (TV2_DIR / folder).mkdir(parents=True, exist_ok=True)
    fl_df = pd.read_csv(BASE_DIR / "data" / "processed" / "features_labels.csv")
    tr_df = fl_df.query("split == 'Train'").reset_index(drop=True)
    va_df = fl_df.query("split == 'Validation'").reset_index(drop=True)
    te_df = fl_df.query("split == 'Test'").reset_index(drop=True)

    X_tr = tr_df[BASE_FEATURES].to_numpy(float)
    yc_tr = tr_df["fail"].to_numpy(float)
    yr_tr = tr_df["score"].to_numpy(float)
    X_va = va_df[BASE_FEATURES].to_numpy(float)
    yc_va = va_df["fail"].to_numpy(float)
    yr_va = va_df["score"].to_numpy(float)
    X_te = te_df[BASE_FEATURES].to_numpy(float)
    yc_te = te_df["fail"].to_numpy(float)
    yr_te = te_df["score"].to_numpy(float)

    # ==========================================================
    # TRACK A: Fine-grained tuning on 6 base features (fair vs TV1)
    # ==========================================================
    space_a = []
    for trees in [60, 100, 150, 200]:
        for depth in [3, 4, 5]:
            for min_leaf in [8, 12, 15, 20]:
                for mf in [2, 3]:
                    space_a.append((trees, depth, min_leaf, mf, 1.0, 0.5, 0.5))
    # Targeted subsampling (max_samples) and slight weight tweaks
    for ms in [0.7, 0.85]:
        for min_leaf in [10, 15]:
            for mf in [2, 3]:
                space_a.append((100, 4, min_leaf, mf, ms, 0.5, 0.5))
                space_a.append((150, 4, min_leaf, mf, ms, 0.6, 0.4))
    space_a = list(dict.fromkeys(space_a))
    print(f"[Track A] Evaluating {len(space_a)} fine-grained configs on 6 base features...")

    t0_all = time.perf_counter()
    rows_a = []
    for idx, (trees, depth, min_leaf, mf, ms, wc, wr) in enumerate(space_a):
        t0 = time.perf_counter()
        ms_arg = None if ms == 1.0 else ms
        rf = MultiTaskRandomForest(
            n_estimators=trees, max_depth=depth, min_samples_leaf=min_leaf,
            max_features=mf, bootstrap=True, max_samples=ms_arg,
            w_clf=wc, w_reg=wr, random_state=MAIN_SEED,
        ).fit(X_tr, yc_tr, yr_tr)
        t_sec = time.perf_counter() - t0
        pv, sv = rf.predict(X_va)
        thr = best_f1_threshold(yc_va, pv)
        mv = compute_metrics(yc_va, pv, yr_va, sv, thr)
        oob_ok = rf.oob_count_ > 0
        m_oob = compute_metrics(yc_tr[oob_ok], rf.oob_p_fail_[oob_ok], yr_tr[oob_ok], rf.oob_pred_score_[oob_ok], thr)
        rows_a.append({
            "config_id": idx, "n_estimators": trees, "max_depth": depth,
            "min_samples_leaf": min_leaf, "max_features": mf, "max_samples": ms,
            "w_clf": wc, "w_reg": wr, "threshold_val": thr,
            "oob_f1": m_oob["f1"], "oob_pr_auc": m_oob["pr_auc"], "oob_mae": m_oob["mae"],
            "val_f1": mv["f1"], "val_precision": mv["precision"], "val_recall": mv["recall"],
            "val_pr_auc": mv["pr_auc"], "val_roc_auc": mv["roc_auc"], "val_brier": mv["brier"],
            "val_mae": mv["mae"], "val_rmse": mv["rmse"], "val_r2": mv["r2"],
            "train_time_sec": t_sec,
        })
    track_a_sec = time.perf_counter() - t0_all

    df_a = pd.DataFrame(rows_a).sort_values(["val_f1", "val_pr_auc", "val_mae"], ascending=[False, False, True]).reset_index(drop=True)
    df_a.to_csv(TV2_DIR / "tuning" / "tuning_round3_base_results.csv", index=False)

    wa = df_a.iloc[0]
    wa_ms = None if float(wa["max_samples"]) == 1.0 else float(wa["max_samples"])
    rf_v3_base = MultiTaskRandomForest(
        n_estimators=int(wa["n_estimators"]), max_depth=int(wa["max_depth"]),
        min_samples_leaf=int(wa["min_samples_leaf"]), max_features=int(wa["max_features"]),
        bootstrap=True, max_samples=wa_ms, w_clf=float(wa["w_clf"]), w_reg=float(wa["w_reg"]),
        random_state=MAIN_SEED,
    ).fit(X_tr, yc_tr, yr_tr)
    pva, sva = rf_v3_base.predict(X_va)
    thra = best_f1_threshold(yc_va, pva)
    pta, sta = rf_v3_base.predict(X_te)
    ma_val = compute_metrics(yc_va, pva, yr_va, sva, thra)
    ma_test = compute_metrics(yc_te, pta, yr_te, sta, thra)

    # ==========================================================
    # TRACK B: Extended leak-free features <= day 27
    # ==========================================================
    print("[Track B] Building extended leak-free features from raw OULAD CSVs...")
    ext_df, bundles = build_extended_features(fl_df)
    ext_df.to_csv(BASE_DIR / "data" / "processed" / "features_labels_extended_r3.csv", index=False)
    tr_ext = ext_df.query("split == 'Train'").reset_index(drop=True)
    va_ext = ext_df.query("split == 'Validation'").reset_index(drop=True)
    te_ext = ext_df.query("split == 'Test'").reset_index(drop=True)

    rows_b = []
    t0_b = time.perf_counter()
    bid = 0
    for bname, fcols in bundles.items():
        Xt_b = tr_ext[fcols].to_numpy(float)
        Xv_b = va_ext[fcols].to_numpy(float)
        mf_choices = sorted(set([max(2, int(np.sqrt(len(fcols)))), max(2, len(fcols) // 2)]))
        for trees in [100, 150]:
            for depth in [4, 5, 6]:
                for min_leaf in [10, 15]:
                    for mf in mf_choices:
                        t0 = time.perf_counter()
                        rf = MultiTaskRandomForest(
                            n_estimators=trees, max_depth=depth, min_samples_leaf=min_leaf,
                            max_features=mf, bootstrap=True, w_clf=0.5, w_reg=0.5, random_state=MAIN_SEED,
                        ).fit(Xt_b, yc_tr, yr_tr)
                        t_sec = time.perf_counter() - t0
                        pv, sv = rf.predict(Xv_b)
                        thr = best_f1_threshold(yc_va, pv)
                        mv = compute_metrics(yc_va, pv, yr_va, sv, thr)
                        oob_ok = rf.oob_count_ > 0
                        m_oob = compute_metrics(yc_tr[oob_ok], rf.oob_p_fail_[oob_ok], yr_tr[oob_ok], rf.oob_pred_score_[oob_ok], thr)
                        rows_b.append({
                            "config_id": bid, "bundle": bname, "n_features": len(fcols),
                            "n_estimators": trees, "max_depth": depth, "min_samples_leaf": min_leaf,
                            "max_features": mf, "threshold_val": thr,
                            "oob_f1": m_oob["f1"], "oob_pr_auc": m_oob["pr_auc"], "oob_mae": m_oob["mae"],
                            "val_f1": mv["f1"], "val_precision": mv["precision"], "val_recall": mv["recall"],
                            "val_pr_auc": mv["pr_auc"], "val_roc_auc": mv["roc_auc"], "val_brier": mv["brier"],
                            "val_mae": mv["mae"], "val_rmse": mv["rmse"], "val_r2": mv["r2"],
                            "train_time_sec": t_sec,
                        })
                        bid += 1
    track_b_sec = time.perf_counter() - t0_b

    df_b = pd.DataFrame(rows_b).sort_values(["val_f1", "val_pr_auc", "val_mae"], ascending=[False, False, True]).reset_index(drop=True)
    df_b.to_csv(TV2_DIR / "tuning" / "tuning_round3_extended_results.csv", index=False)

    # Best extended bundle chosen strictly by Validation PR-AUC (ranking quality) and by Validation F1
    wb_f1 = df_b.iloc[0]
    wb_pr = df_b.sort_values(["val_pr_auc", "val_mae"], ascending=[False, True]).iloc[0]

    def fit_eval_ext(row):
        fcols = bundles[row["bundle"]]
        rf = MultiTaskRandomForest(
            n_estimators=int(row["n_estimators"]), max_depth=int(row["max_depth"]),
            min_samples_leaf=int(row["min_samples_leaf"]), max_features=int(row["max_features"]),
            bootstrap=True, w_clf=0.5, w_reg=0.5, random_state=MAIN_SEED,
        ).fit(tr_ext[fcols].to_numpy(float), yc_tr, yr_tr)
        pv, sv = rf.predict(va_ext[fcols].to_numpy(float))
        thr = best_f1_threshold(yc_va, pv)
        pt, st = rf.predict(te_ext[fcols].to_numpy(float))
        return rf, fcols, thr, compute_metrics(yc_va, pv, yr_va, sv, thr), compute_metrics(yc_te, pt, yr_te, st, thr)

    rf_ext_f1, fcols_f1, thr_ext_f1, mv_ext_f1, mt_ext_f1 = fit_eval_ext(wb_f1)
    rf_ext_pr, fcols_pr, thr_ext_pr, mv_ext_pr, mt_ext_pr = fit_eval_ext(wb_pr)

    # ==========================================================
    # Multi-seed stability (5 seeds) for Track A winner & Track B (Val PR-AUC) winner
    # ==========================================================
    ms_rows = []
    for sd in MULTI_SEEDS:
        # Track A
        rfa = MultiTaskRandomForest(
            n_estimators=int(wa["n_estimators"]), max_depth=int(wa["max_depth"]),
            min_samples_leaf=int(wa["min_samples_leaf"]), max_features=int(wa["max_features"]),
            bootstrap=True, max_samples=wa_ms, w_clf=float(wa["w_clf"]), w_reg=float(wa["w_reg"]),
            random_state=sd,
        ).fit(X_tr, yc_tr, yr_tr)
        pv, sv = rfa.predict(X_va)
        th = best_f1_threshold(yc_va, pv)
        pt, st = rfa.predict(X_te)
        mta = compute_metrics(yc_te, pt, yr_te, st, th)
        ms_rows.append({"track": "TrackA_v3_base6", "seed": sd, "threshold": th, **{f"test_{k}": v for k, v in mta.items() if k in ["f1", "recall", "precision", "pr_auc", "roc_auc", "mae", "rmse", "r2"]}})

        # Track B (Val PR-AUC winner)
        rfb = MultiTaskRandomForest(
            n_estimators=int(wb_pr["n_estimators"]), max_depth=int(wb_pr["max_depth"]),
            min_samples_leaf=int(wb_pr["min_samples_leaf"]), max_features=int(wb_pr["max_features"]),
            bootstrap=True, w_clf=0.5, w_reg=0.5, random_state=sd,
        ).fit(tr_ext[fcols_pr].to_numpy(float), yc_tr, yr_tr)
        pv, sv = rfb.predict(va_ext[fcols_pr].to_numpy(float))
        th = best_f1_threshold(yc_va, pv)
        pt, st = rfb.predict(te_ext[fcols_pr].to_numpy(float))
        mtb = compute_metrics(yc_te, pt, yr_te, st, th)
        ms_rows.append({"track": "TrackB_v3_ext_PRAUC", "seed": sd, "threshold": th, **{f"test_{k}": v for k, v in mtb.items() if k in ["f1", "recall", "precision", "pr_auc", "roc_auc", "mae", "rmse", "r2"]}})

    ms_df = pd.DataFrame(ms_rows)
    ms_df.to_csv(TV2_DIR / "diagnostics" / "multiseed_round3_results.csv", index=False)

    # ==========================================================
    # Save models & predictions (exact 8-column schema matching TV1)
    # ==========================================================
    non_train_idx = fl_df["split"] != "Train"
    pred_base = fl_df.loc[non_train_idx, KEYS + ["split", "id_assessment"]].copy()
    pf_b, sc_b = rf_v3_base.predict(fl_df.loc[non_train_idx, BASE_FEATURES].to_numpy(float))
    pred_base["p_fail"] = pf_b
    pred_base["pred_fail"] = (pf_b >= thra).astype(int)
    pred_base["pred_score"] = sc_b
    pred_base.to_csv(TV2_DIR / "predictions" / "rf_mt_v3_base_predictions.csv", index=False)

    pred_ext = ext_df.loc[non_train_idx, KEYS + ["split", "id_assessment"]].copy()
    pf_e, sc_e = rf_ext_pr.predict(ext_df.loc[non_train_idx, fcols_pr].to_numpy(float))
    pred_ext["p_fail"] = pf_e
    pred_ext["pred_fail"] = (pf_e >= thr_ext_pr).astype(int)
    pred_ext["pred_score"] = sc_e
    pred_ext.to_csv(TV2_DIR / "predictions" / "rf_mt_v3_ext_predictions.csv", index=False)

    m_base_path = MODELS_DIR / "rf_multitask_v3_base.joblib"
    m_ext_path = MODELS_DIR / "rf_multitask_v3_ext.joblib"
    joblib.dump({"model": rf_v3_base, "features": BASE_FEATURES, "threshold": thra, "params": rf_v3_base.get_params()}, m_base_path)
    joblib.dump({"model": rf_ext_pr, "features": fcols_pr, "threshold": thr_ext_pr, "bundle": str(wb_pr["bundle"]), "params": rf_ext_pr.get_params()}, m_ext_path)

    # ==========================================================
    # Comparison table across ALL rounds + TV1
    # ==========================================================
    r2_comp = pd.read_csv(TV2_DIR / "metrics" / "optimization_comparison.csv")
    new_rows = [
        {"model": f"TV2_v3_base6_F1 ({int(wa['n_estimators'])},d{int(wa['max_depth'])},l{int(wa['min_samples_leaf'])},mf{int(wa['max_features'])},ms={wa['max_samples']})",
         "val_f1": ma_val["f1"], "val_pr_auc": ma_val["pr_auc"], "val_mae": ma_val["mae"],
         "test_f1": ma_test["f1"], "test_recall": ma_test["recall"], "test_pr_auc": ma_test["pr_auc"], "test_roc_auc": ma_test["roc_auc"],
         "test_mae": ma_test["mae"], "test_rmse": ma_test["rmse"], "test_r2": ma_test["r2"]},
        {"model": f"TV2_v3_ext_F1 ({wb_f1['bundle']}, {len(fcols_f1)}f)",
         "val_f1": mv_ext_f1["f1"], "val_pr_auc": mv_ext_f1["pr_auc"], "val_mae": mv_ext_f1["mae"],
         "test_f1": mt_ext_f1["f1"], "test_recall": mt_ext_f1["recall"], "test_pr_auc": mt_ext_f1["pr_auc"], "test_roc_auc": mt_ext_f1["roc_auc"],
         "test_mae": mt_ext_f1["mae"], "test_rmse": mt_ext_f1["rmse"], "test_r2": mt_ext_f1["r2"]},
        {"model": f"TV2_v3_ext_PRAUC ({wb_pr['bundle']}, {len(fcols_pr)}f)",
         "val_f1": mv_ext_pr["f1"], "val_pr_auc": mv_ext_pr["pr_auc"], "val_mae": mv_ext_pr["mae"],
         "test_f1": mt_ext_pr["f1"], "test_recall": mt_ext_pr["recall"], "test_pr_auc": mt_ext_pr["pr_auc"], "test_roc_auc": mt_ext_pr["roc_auc"],
         "test_mae": mt_ext_pr["mae"], "test_rmse": mt_ext_pr["rmse"], "test_r2": mt_ext_pr["r2"]},
    ]
    comp3 = pd.concat([r2_comp, pd.DataFrame(new_rows)], ignore_index=True)
    comp3.to_csv(TV2_DIR / "metrics" / "optimization_round3_comparison.csv", index=False)

    # Chart
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    labels = ["TV1\nRF riêng", "v1\n(6f)", "v2\n(6f,F1)", "v2\n(6f,PR)", "v3 base\n(6f,F1)", "v3 ext\n(mở rộng,F1)", "v3 ext\n(mở rộng,PR)"]
    x = np.arange(len(labels))
    colors = ["#6356ad", "#94a3b8", "#38bdf8", "#0284c7", "#176778", "#f59e0b", "#df7326"]

    for ax, col, title, ylim, fmt in [
        (axes[0], "test_f1", "Test F1 (lớp fail)", (0, 0.50), "{:.3f}"),
        (axes[1], "test_pr_auc", "Test PR-AUC (lớp fail)", (0, 0.45), "{:.3f}"),
        (axes[2], "test_mae", "Test MAE (điểm, thấp hơn tốt)", (8.3, 9.2), "{:.2f}"),
    ]:
        ax.bar(x, comp3[col], color=colors)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.6)
        ax.set_ylim(*ylim); ax.set_title(title)
        for i, v in enumerate(comp3[col]):
            ax.text(i, v + (ylim[1] - ylim[0]) * 0.02, fmt.format(v), ha="center", fontsize=7.6)
    fig.suptitle("So sánh TV1 và cả 3 vòng tối ưu TV2 (Track A: 6 gốc | Track B: mở rộng ≤ tuần 4)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(REPORT_DIR / "optimization_round3.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Metadata
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256_file(Path(__file__)),
        "track_a_configs": int(len(df_a)),
        "track_a_time_sec": float(track_a_sec),
        "track_b_configs": int(len(df_b)),
        "track_b_time_sec": float(track_b_sec),
        "track_a_winner": {"params": rf_v3_base.get_params(), "threshold": thra, "val": ma_val, "test": ma_test},
        "track_b_winner_f1": {"bundle": str(wb_f1["bundle"]), "features": fcols_f1, "params": rf_ext_f1.get_params(), "threshold": thr_ext_f1, "val": mv_ext_f1, "test": mt_ext_f1},
        "track_b_winner_prauc": {"bundle": str(wb_pr["bundle"]), "features": fcols_pr, "params": rf_ext_pr.get_params(), "threshold": thr_ext_pr, "val": mv_ext_pr, "test": mt_ext_pr},
    }
    (TV2_DIR / "metadata" / "optimization_round3_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ROUND 3 FULL COMPARISON ===")
    print(comp3.to_string(index=False))
    print("\n=== ROUND 3 MULTI-SEED SUMMARY (mean ± std) ===")
    for trk in ["TrackA_v3_base6", "TrackB_v3_ext_PRAUC"]:
        sub = ms_df.query("track == @trk")[["test_f1", "test_recall", "test_pr_auc", "test_mae", "test_rmse"]]
        print(f"\n{trk}:")
        print(pd.DataFrame({"mean": sub.mean(), "std": sub.std(ddof=1)}).T.to_string())


if __name__ == "__main__":
    main()
