"""Full reproducible experiment runner for Learning Radar — Member 2.

Saves all artifacts required by docs/TV2_YeuCau_Va_Checklist_LuuTru.md into:
  - evidence/TV2/
  - report/TV2/charts/
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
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
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from multitask_tree import MultiTaskDecisionTree, MultiTaskRandomForest, _Node

BASE_DIR = Path(__file__).resolve().parents[1]  # ML_BCCK/
TV1_DIR = BASE_DIR / "evidence" / "TV1"
TV2_DIR = BASE_DIR / "evidence" / "TV2"
MODELS_DIR = TV2_DIR / "models"
REPORT_DIR = BASE_DIR / "docs" / "report" / "TV2" / "charts"

KEYS = ["code_module", "code_presentation", "id_student"]
FEATURES = ["active_days", "total_clicks", "clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4"]
MAIN_SEED = 42
MULTI_SEEDS = [0, 1, 2, 42, 100]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def best_f1_threshold(y_true: np.ndarray, p_fail: np.ndarray) -> Tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, p_fail)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-15)
    # Exclude the final sentinel point where threshold does not exist
    idx = int(np.argmax(f1[:-1]))
    return float(thresholds[idx]), float(f1[idx])


def compute_metrics(
    y_clf: np.ndarray,
    p_fail: np.ndarray,
    y_reg: np.ndarray,
    pred_score: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    pred_fail = (p_fail >= threshold).astype(int)
    cm = confusion_matrix(y_clf, pred_fail, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    rmse = float(np.sqrt(mean_squared_error(y_reg, pred_score)))
    has_both_classes = len(np.unique(y_clf)) == 2
    return {
        "n": int(len(y_clf)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_clf, pred_fail)),
        "precision": float(precision_score(y_clf, pred_fail, zero_division=0)),
        "recall": float(recall_score(y_clf, pred_fail, zero_division=0)),
        "f1": float(f1_score(y_clf, pred_fail, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_clf, p_fail)) if has_both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_clf, p_fail)) if has_both_classes else float("nan"),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "mae": float(mean_absolute_error(y_reg, pred_score)),
        "rmse": rmse,
        "r2": float(r2_score(y_reg, pred_score)),
    }


def permutation_importance_mt(
    model,
    X: np.ndarray,
    y_clf: np.ndarray,
    y_reg: np.ndarray,
    feature_names: List[str],
    threshold: float,
    n_repeats: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p0, s0 = model.predict(X)
    base_f1 = f1_score(y_clf, (p0 >= threshold).astype(int), zero_division=0)
    base_prauc = average_precision_score(y_clf, p0)
    base_mae = mean_absolute_error(y_reg, s0)

    rows = []
    for j, fname in enumerate(feature_names):
        df1, dprauc, dmae = [], [], []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            pp, sp = model.predict(Xp)
            df1.append(base_f1 - f1_score(y_clf, (pp >= threshold).astype(int), zero_division=0))
            dprauc.append(base_prauc - average_precision_score(y_clf, pp))
            dmae.append(mean_absolute_error(y_reg, sp) - base_mae)
        rows.append(
            {
                "feature": fname,
                "f1_drop_mean": float(np.mean(df1)),
                "f1_drop_std": float(np.std(df1)),
                "pr_auc_drop_mean": float(np.mean(dprauc)),
                "pr_auc_drop_std": float(np.std(dprauc)),
                "mae_increase_mean": float(np.mean(dmae)),
                "mae_increase_std": float(np.std(dmae)),
                "impurity_importance": float(model.feature_importances_[j]),
            }
        )
    return pd.DataFrame(rows)


def plot_tree_diagram(tree: MultiTaskDecisionTree, feature_names: List[str], out_path: Path, max_depth: int = 3) -> None:
    """Draw a clean, readable diagram of the top levels of a MultiTaskDecisionTree."""
    positions: Dict[int, Tuple[float, float]] = {}
    nodes: Dict[int, _Node] = {}
    edges: List[Tuple[int, int, str]] = []
    leaf_x = 0.0

    def _layout(node: _Node, depth: int) -> float:
        nonlocal leaf_x
        nid = id(node)
        nodes[nid] = node
        stop = node.is_leaf or depth >= max_depth
        if stop:
            x = leaf_x
            leaf_x += 1.0
            positions[nid] = (x, -depth)
            return x
        lx = _layout(node.left, depth + 1)  # type: ignore[arg-type]
        rx = _layout(node.right, depth + 1)  # type: ignore[arg-type]
        x = 0.5 * (lx + rx)
        positions[nid] = (x, -depth)
        edges.append((nid, id(node.left), "≤"))
        edges.append((nid, id(node.right), ">"))
        return x

    assert tree.root_ is not None
    _layout(tree.root_, 0)

    n_cols = max(leaf_x, 1.0)
    fig, ax = plt.subplots(figsize=(max(11, n_cols * 1.9), max(5.5, (max_depth + 1) * 1.75)))
    ax.axis("off")

    for pid, cid, sym in edges:
        px, py = positions[pid]
        cx, cy = positions[cid]
        ax.plot([px, cx], [py, cy], color="#5b6b7a", lw=1.4, zorder=1)
        mx, my = 0.5 * (px + cx), 0.5 * (py + cy) + 0.06
        ax.text(mx, my, sym, fontsize=8.5, color="#334155", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    for nid, node in nodes.items():
        x, y = positions[nid]
        is_display_leaf = node.is_leaf or node.depth >= max_depth
        if is_display_leaf:
            label = f"Lá\nn={node.n_samples}\np_fail={node.p_fail:.2f}\nscore={node.pred_score:.1f}"
            fc = "#fce7d6" if node.p_fail >= 0.25 else "#e3f2ec"
            ec = "#d97706" if node.p_fail >= 0.25 else "#176778"
        else:
            fname = feature_names[node.feature_idx]  # type: ignore[index]
            label = (
                f"{fname} ≤ {node.threshold:.1f}\n"
                f"n={node.n_samples} | p={node.p_fail:.2f}\nscore={node.pred_score:.1f}"
            )
            fc = "#eef2ff"
            ec = "#4f46e5"
        ax.text(
            x, y, label, ha="center", va="center", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=1.2),
            zorder=2,
        )

    ax.set_xlim(-0.7, leaf_x - 0.3)
    ax.set_ylim(-max_depth - 0.65, 0.55)
    ax.set_title("Minh họa cấu trúc Decision Tree đa nhiệm (3 tầng đầu, dữ liệu Train)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(imp_df: pd.DataFrame, out_path: Path) -> None:
    df_p = imp_df.sort_values("pr_auc_drop_mean", ascending=True)
    df_r = imp_df.sort_values("mae_increase_mean", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].barh(df_p["feature"], df_p["pr_auc_drop_mean"], xerr=df_p["pr_auc_drop_std"], color="#176778", capsize=3)
    axes[0].axvline(0, color="#64748b", lw=0.8, ls="--")
    axes[0].set_title("Phân loại fail (PR-AUC giảm khi hoán vị)")
    axes[0].set_xlabel("Mức giảm PR-AUC (mean ± std)")

    axes[1].barh(df_r["feature"], df_r["mae_increase_mean"], xerr=df_r["mae_increase_std"], color="#df7326", capsize=3)
    axes[1].axvline(0, color="#64748b", lw=0.8, ls="--")
    axes[1].set_title("Hồi quy score (MAE tăng khi hoán vị)")
    axes[1].set_xlabel("Mức tăng MAE theo điểm (mean ± std)")

    fig.suptitle("Permutation Importance trên tập Validation — RF đa nhiệm", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_pr_and_threshold(
    y_val: np.ndarray,
    p_val_rf: np.ndarray,
    thr_rf: float,
    p_val_tv1: np.ndarray,
    out_path: Path,
) -> pd.DataFrame:
    prec, rec, thr = precision_recall_curve(y_val, p_val_rf)
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-15)
    ap_rf = average_precision_score(y_val, p_val_rf)
    ap_tv1 = average_precision_score(y_val, p_val_tv1)
    prec1, rec1, _ = precision_recall_curve(y_val, p_val_tv1)

    curve_df = pd.DataFrame(
        {"threshold": thr, "precision": prec[:-1], "recall": rec[:-1], "f1": f1[:-1]}
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(rec, prec, color="#176778", lw=2, label=f"RF đa nhiệm (PR-AUC={ap_rf:.3f})")
    axes[0].plot(rec1, prec1, color="#6356ad", lw=1.6, ls="--", label=f"RF độc lập TV1 (PR-AUC={ap_tv1:.3f})")
    axes[0].axhline(y_val.mean(), color="#94a3b8", lw=1, ls=":", label=f"Baseline ngẫu nhiên ({y_val.mean():.3f})")
    axes[0].set(xlabel="Recall (lớp fail)", ylabel="Precision (lớp fail)", title="Đường cong Precision-Recall (Validation)")
    axes[0].legend(fontsize=8.5)

    axes[1].plot(thr, f1[:-1], color="#176778", lw=2, label="F1")
    axes[1].plot(thr, prec[:-1], color="#df7326", lw=1.2, alpha=0.8, label="Precision")
    axes[1].plot(thr, rec[:-1], color="#6356ad", lw=1.2, alpha=0.8, label="Recall")
    axes[1].axvline(thr_rf, color="#dc2626", lw=1.3, ls="--", label=f"Ngưỡng chọn ({thr_rf:.3f})")
    axes[1].axvline(0.5, color="#475569", lw=1.0, ls=":", label="Ngưỡng mặc định (0.50)")
    axes[1].set(xlabel="Ngưỡng xác suất p_fail", ylabel="Giá trị chỉ số", title="F1 / Precision / Recall theo ngưỡng (Validation)")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return curve_df


def main() -> None:
    for folder in ("metrics", "predictions", "tuning", "diagnostics", "metadata", "models"):
        (TV2_DIR / folder).mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fl_path = BASE_DIR / "data" / "processed" / "features_labels.csv"
    tv1_pred_path = TV1_DIR / "rf_predictions.csv"
    df = pd.read_csv(fl_path)
    tv1_pred = pd.read_csv(tv1_pred_path)

    train_df = df.query("split == 'Train'").reset_index(drop=True)
    val_df = df.query("split == 'Validation'").reset_index(drop=True)
    test_df = df.query("split == 'Test'").reset_index(drop=True)

    X_tr, yc_tr, yr_tr = train_df[FEATURES].to_numpy(float), train_df["fail"].to_numpy(float), train_df["score"].to_numpy(float)
    X_va, yc_va, yr_va = val_df[FEATURES].to_numpy(float), val_df["fail"].to_numpy(float), val_df["score"].to_numpy(float)
    X_te, yc_te, yr_te = test_df[FEATURES].to_numpy(float), test_df["fail"].to_numpy(float), test_df["score"].to_numpy(float)

    # 1. Data summary JSON
    p1_tr = float(yc_tr.mean())
    data_summary = {
        "input_file": "data/processed/features_labels.csv",
        "input_sha256": sha256_file(fl_path),
        "tv1_predictions_sha256": sha256_file(tv1_pred_path),
        "n_total": int(len(df)),
        "n_features": len(FEATURES),
        "features": FEATURES,
        "split_strategy": "temporal_by_presentation (2013J=Train, 2014B=Validation, 2014J=Test; no random k-fold, no stratify)",
        "preprocessing": {
            "missing_values_in_features_labels": int(df[FEATURES + ["fail", "score"]].isna().sum().sum()),
            "encoding": "none (all 6 features are numeric)",
            "scaling": "none for tree inputs; gini_scale & mse_scale computed on Train root only",
            "oversampling": "none (no SMOTE)",
        },
        "train_normalization_scales": {
            "gini_scale": float(2.0 * p1_tr * (1.0 - p1_tr)),
            "mse_scale": float(np.var(yr_tr)),
        },
        "splits": {},
    }
    for sp_name, sp_df in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        sc = sp_df["score"]
        data_summary["splits"][sp_name] = {
            "code_presentation": sp_df["code_presentation"].unique().tolist(),
            "id_assessment": [int(x) for x in sp_df["id_assessment"].unique().tolist()],
            "n_samples": int(len(sp_df)),
            "fail_0": int((sp_df["fail"] == 0).sum()),
            "fail_1": int((sp_df["fail"] == 1).sum()),
            "fail_rate": float(sp_df["fail"].mean()),
            "score_stats": {
                "mean": float(sc.mean()),
                "std": float(sc.std()),
                "min": float(sc.min()),
                "q25": float(sc.quantile(0.25)),
                "median": float(sc.median()),
                "q75": float(sc.quantile(0.75)),
                "max": float(sc.max()),
            },
        }
    (TV2_DIR / "metadata" / "data_summary.json").write_text(json.dumps(data_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Tuning Grid Search on Validation (both DT multi-task & RF multi-task)
    tuning_rows = []
    dt_candidates = {}
    rf_candidates = {}

    # 2a. Multi-task Decision Tree grid
    for depth in [3, 4, 6, 8]:
        for w_clf, w_reg in [(0.5, 0.5), (0.7, 0.3), (0.3, 0.7)]:
            t0 = time.perf_counter()
            dt = MultiTaskDecisionTree(
                max_depth=depth, min_samples_split=2, min_samples_leaf=10,
                max_features=None, w_clf=w_clf, w_reg=w_reg, random_state=MAIN_SEED
            ).fit(X_tr, yc_tr, yr_tr)
            train_sec = time.perf_counter() - t0
            pt, st = dt.predict(X_tr)
            pv, sv = dt.predict(X_va)
            thr, _ = best_f1_threshold(yc_va, pv)
            m_tr = compute_metrics(yc_tr, pt, yr_tr, st, thr)
            m_va = compute_metrics(yc_va, pv, yr_va, sv, thr)
            key = (depth, w_clf, w_reg)
            dt_candidates[key] = (dt, thr)
            tuning_rows.append({
                "model_family": "DT_multitask",
                "n_estimators": 1,
                "max_depth": depth,
                "max_features": "all",
                "min_samples_leaf": 10,
                "bootstrap": False,
                "w_clf": w_clf,
                "w_reg": w_reg,
                "threshold": thr,
                "train_f1": m_tr["f1"],
                "train_pr_auc": m_tr["pr_auc"],
                "train_mae": m_tr["mae"],
                "train_r2": m_tr["r2"],
                "oob_f1": np.nan,
                "oob_mae": np.nan,
                "val_f1": m_va["f1"],
                "val_precision": m_va["precision"],
                "val_recall": m_va["recall"],
                "val_roc_auc": m_va["roc_auc"],
                "val_pr_auc": m_va["pr_auc"],
                "val_mae": m_va["mae"],
                "val_rmse": m_va["rmse"],
                "val_r2": m_va["r2"],
                "train_time_sec": train_sec,
            })

    # 2b. Multi-task Random Forest grid
    for trees in [30, 60]:
        for depth in [4, 8]:
            for mf in ["sqrt", 3]:
                t0 = time.perf_counter()
                rf = MultiTaskRandomForest(
                    n_estimators=trees, max_depth=depth, min_samples_split=2, min_samples_leaf=10,
                    max_features=mf, bootstrap=True, w_clf=0.5, w_reg=0.5, random_state=MAIN_SEED
                ).fit(X_tr, yc_tr, yr_tr)
                train_sec = time.perf_counter() - t0
                pt, st = rf.predict(X_tr)
                pv, sv = rf.predict(X_va)
                thr, _ = best_f1_threshold(yc_va, pv)
                m_tr = compute_metrics(yc_tr, pt, yr_tr, st, thr)
                m_va = compute_metrics(yc_va, pv, yr_va, sv, thr)
                oob_ok = rf.oob_count_ > 0
                m_oob = compute_metrics(yc_tr[oob_ok], rf.oob_p_fail_[oob_ok], yr_tr[oob_ok], rf.oob_pred_score_[oob_ok], thr)
                key = (trees, depth, mf)
                rf_candidates[key] = (rf, thr)
                tuning_rows.append({
                    "model_family": "RF_multitask",
                    "n_estimators": trees,
                    "max_depth": depth,
                    "max_features": str(mf),
                    "min_samples_leaf": 10,
                    "bootstrap": True,
                    "w_clf": 0.5,
                    "w_reg": 0.5,
                    "threshold": thr,
                    "train_f1": m_tr["f1"],
                    "train_pr_auc": m_tr["pr_auc"],
                    "train_mae": m_tr["mae"],
                    "train_r2": m_tr["r2"],
                    "oob_f1": m_oob["f1"],
                    "oob_mae": m_oob["mae"],
                    "val_f1": m_va["f1"],
                    "val_precision": m_va["precision"],
                    "val_recall": m_va["recall"],
                    "val_roc_auc": m_va["roc_auc"],
                    "val_pr_auc": m_va["pr_auc"],
                    "val_mae": m_va["mae"],
                    "val_rmse": m_va["rmse"],
                    "val_r2": m_va["r2"],
                    "train_time_sec": train_sec,
                })

    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        ["model_family", "val_f1", "val_mae"], ascending=[True, False, True]
    ).reset_index(drop=True)
    tuning_df.to_csv(TV2_DIR / "tuning" / "tuning_results.csv", index=False)

    # Pick winners per family strictly on Validation (F1 desc, MAE asc)
    best_dt_row = tuning_df.query("model_family == 'DT_multitask'").iloc[0]
    best_rf_row = tuning_df.query("model_family == 'RF_multitask'").iloc[0]

    best_dt_key = (int(best_dt_row["max_depth"]), float(best_dt_row["w_clf"]), float(best_dt_row["w_reg"]))
    best_rf_mf = int(best_rf_row["max_features"]) if best_rf_row["max_features"].isdigit() else best_rf_row["max_features"]
    best_rf_key = (int(best_rf_row["n_estimators"]), int(best_rf_row["max_depth"]), best_rf_mf)

    best_dt, best_dt_thr = dt_candidates[best_dt_key]
    best_rf, best_rf_thr = rf_candidates[best_rf_key]

    # 3. Weight ablation table for RF_multitask at winning (trees, depth, max_features)
    weight_rows = []
    for w_clf, w_reg in [(1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.0, 1.0)]:
        rf_w = MultiTaskRandomForest(
            n_estimators=best_rf_key[0], max_depth=best_rf_key[1], min_samples_leaf=10,
            max_features=best_rf_key[2], bootstrap=True, w_clf=w_clf, w_reg=w_reg, random_state=MAIN_SEED
        ).fit(X_tr, yc_tr, yr_tr)
        pv, sv = rf_w.predict(X_va)
        thr_w, _ = best_f1_threshold(yc_va, pv)
        mv = compute_metrics(yc_va, pv, yr_va, sv, thr_w)
        pt, st = rf_w.predict(X_te)
        mt = compute_metrics(yc_te, pt, yr_te, st, thr_w)
        weight_rows.append({
            "w_clf": w_clf, "w_reg": w_reg, "threshold": thr_w,
            "val_f1": mv["f1"], "val_pr_auc": mv["pr_auc"], "val_mae": mv["mae"],
            "test_f1": mt["f1"], "test_recall": mt["recall"], "test_pr_auc": mt["pr_auc"], "test_mae": mt["mae"],
        })
    pd.DataFrame(weight_rows).to_csv(TV2_DIR / "diagnostics" / "weight_ablation.csv", index=False)

    # 4. Save predictions (exact 8-column schema matching TV1)
    def make_pred_df(model, thr: float) -> pd.DataFrame:
        non_train = df.loc[df["split"] != "Train", KEYS + ["split", "id_assessment"]].copy()
        pf, sc = model.predict(df.loc[non_train.index, FEATURES].to_numpy(float))
        non_train["p_fail"] = pf
        non_train["pred_fail"] = (pf >= thr).astype(int)
        non_train["pred_score"] = sc
        assert non_train["p_fail"].between(0, 1).all()
        assert non_train["pred_score"].between(0, 100).all()
        assert not non_train.isna().any().any()
        assert len(non_train) == len(val_df) + len(test_df)
        return non_train.reset_index(drop=True)

    dt_pred_df = make_pred_df(best_dt, best_dt_thr)
    rf_pred_df = make_pred_df(best_rf, best_rf_thr)
    dt_pred_df.to_csv(TV2_DIR / "predictions" / "dt_predictions.csv", index=False)
    rf_pred_df.to_csv(TV2_DIR / "predictions" / "rf_mt_predictions.csv", index=False)

    # 5. Metrics summary (Dummy baseline, TV1 RF separate, DT multitask, RF multitask) across splits
    metrics_rows = []

    def add_row(name: str, split: str, metrics: Dict[str, float]) -> None:
        metrics_rows.append({"model": name, "split": split, **metrics})

    # Dummy baseline (predict majority class probability = train fail_rate, median score)
    dummy_p = float(yc_tr.mean())
    dummy_s = float(np.median(yr_tr))
    for sp, yc, yr in [("Train", yc_tr, yr_tr), ("Validation", yc_va, yr_va), ("Test", yc_te, yr_te)]:
        add_row("Dummy_baseline", sp, compute_metrics(yc, np.full_like(yc, dummy_p), yr, np.full_like(yr, dummy_s), 0.5))

    # TV1 separate Random Forests (Validation & Test from evidence/TV1/rf_predictions.csv)
    tv1_val_m = tv1_pred.query("split == 'Validation'").merge(val_df[KEYS + ["fail", "score"]], on=KEYS, how="inner")
    tv1_test_m = tv1_pred.query("split == 'Test'").merge(test_df[KEYS + ["fail", "score"]], on=KEYS, how="inner")
    tv1_val_csv = pd.read_csv(TV1_DIR / "validation.csv")
    tv1_thr = float(tv1_val_csv.iloc[0]["threshold"])
    add_row("RF_separate_TV1", "Validation", compute_metrics(
        tv1_val_m["fail"].to_numpy(), tv1_val_m["p_fail"].to_numpy(),
        tv1_val_m["score"].to_numpy(), tv1_val_m["pred_score"].to_numpy(), tv1_thr
    ))
    add_row("RF_separate_TV1", "Test", compute_metrics(
        tv1_test_m["fail"].to_numpy(), tv1_test_m["p_fail"].to_numpy(),
        tv1_test_m["score"].to_numpy(), tv1_test_m["pred_score"].to_numpy(), tv1_thr
    ))

    # DT_multitask
    for sp, X, yc, yr in [("Train", X_tr, yc_tr, yr_tr), ("Validation", X_va, yc_va, yr_va), ("Test", X_te, yc_te, yr_te)]:
        pf, sc = best_dt.predict(X)
        add_row("DT_multitask", sp, compute_metrics(yc, pf, yr, sc, best_dt_thr))

    # RF_multitask (also record default threshold 0.5 on Test for comparison + OOB)
    t_pred0 = time.perf_counter()
    pf_va_rf, sc_va_rf = best_rf.predict(X_va)
    pf_te_rf, sc_te_rf = best_rf.predict(X_te)
    predict_sec = time.perf_counter() - t_pred0

    pf_tr_rf, sc_tr_rf = best_rf.predict(X_tr)
    add_row("RF_multitask", "Train", compute_metrics(yc_tr, pf_tr_rf, yr_tr, sc_tr_rf, best_rf_thr))
    oob_ok = best_rf.oob_count_ > 0
    add_row("RF_multitask", "OOB", compute_metrics(
        yc_tr[oob_ok], best_rf.oob_p_fail_[oob_ok], yr_tr[oob_ok], best_rf.oob_pred_score_[oob_ok], best_rf_thr
    ))
    add_row("RF_multitask", "Validation", compute_metrics(yc_va, pf_va_rf, yr_va, sc_va_rf, best_rf_thr))
    add_row("RF_multitask", "Test", compute_metrics(yc_te, pf_te_rf, yr_te, sc_te_rf, best_rf_thr))
    add_row("RF_multitask_thr0.5", "Test", compute_metrics(yc_te, pf_te_rf, yr_te, sc_te_rf, 0.5))

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(TV2_DIR / "metrics" / "metrics_summary.csv", index=False)

    # 6. Multi-seed stability check for winning RF_multitask config
    ms_rows = []
    for sd in MULTI_SEEDS:
        rf_s = MultiTaskRandomForest(
            n_estimators=best_rf_key[0], max_depth=best_rf_key[1], min_samples_leaf=10,
            max_features=best_rf_key[2], bootstrap=True, w_clf=0.5, w_reg=0.5, random_state=sd
        ).fit(X_tr, yc_tr, yr_tr)
        pvs, svs = rf_s.predict(X_va)
        thrs, _ = best_f1_threshold(yc_va, pvs)
        mv = compute_metrics(yc_va, pvs, yr_va, svs, thrs)
        pts, sts = rf_s.predict(X_te)
        mt = compute_metrics(yc_te, pts, yr_te, sts, thrs)
        ms_rows.append({
            "seed": sd, "threshold": thrs,
            "val_f1": mv["f1"], "val_recall": mv["recall"], "val_pr_auc": mv["pr_auc"],
            "val_mae": mv["mae"], "val_rmse": mv["rmse"],
            "test_f1": mt["f1"], "test_recall": mt["recall"], "test_precision": mt["precision"],
            "test_pr_auc": mt["pr_auc"], "test_roc_auc": mt["roc_auc"],
            "test_mae": mt["mae"], "test_rmse": mt["rmse"], "test_r2": mt["r2"],
        })
    ms_df = pd.DataFrame(ms_rows)
    mean_row = {"seed": "mean"}
    std_row = {"seed": "std"}
    for col in ms_df.columns[1:]:
        mean_row[col] = float(ms_df[col].mean())
        std_row[col] = float(ms_df[col].std(ddof=1))
    ms_out = pd.concat([ms_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    ms_out.to_csv(TV2_DIR / "diagnostics" / "multiseed_results.csv", index=False)

    # 7. Permutation importance on Validation (RF_multitask)
    imp_df = permutation_importance_mt(
        best_rf, X_va, yc_va, yr_va, FEATURES, best_rf_thr, n_repeats=25, seed=MAIN_SEED
    )
    imp_df.to_csv(TV2_DIR / "diagnostics" / "permutation_importance.csv", index=False)

    # 8. Error analysis on Test (RF_multitask)
    te_eval = test_df.copy()
    te_eval["p_fail"] = pf_te_rf
    te_eval["pred_fail"] = (pf_te_rf >= best_rf_thr).astype(int)
    te_eval["pred_score"] = sc_te_rf
    te_eval["abs_err"] = (te_eval["score"] - te_eval["pred_score"]).abs()

    q25_clicks = float(train_df["total_clicks"].quantile(0.25))
    err_groups = [
        ("Toàn bộ Test", te_eval),
        ("Lớp thật: Qua môn (fail=0)", te_eval.query("fail == 0")),
        ("Lớp thật: Trượt (fail=1)", te_eval.query("fail == 1")),
        (f"Ít tương tác (total_clicks ≤ Q25={q25_clicks:.0f})", te_eval.query(f"total_clicks <= {q25_clicks}")),
        (f"Tương tác cao hơn (total_clicks > Q25={q25_clicks:.0f})", te_eval.query(f"total_clicks > {q25_clicks}")),
        ("Không hoạt động (active_days == 0)", te_eval.query("active_days == 0")),
        ("Điểm thấp (< 60)", te_eval.query("score < 60")),
        ("Điểm cao (≥ 80)", te_eval.query("score >= 80")),
    ]
    err_rows = []
    for gname, gdf in err_groups:
        n_g = len(gdf)
        if n_g == 0:
            continue
        fp_rate = float(((gdf["fail"] == 0) & (gdf["pred_fail"] == 1)).mean())
        fn_rate = float(((gdf["fail"] == 1) & (gdf["pred_fail"] == 0)).mean())
        err_rows.append({
            "group": gname,
            "n_samples": int(n_g),
            "actual_fail_rate": float(gdf["fail"].mean()),
            "predicted_fail_rate": float(gdf["pred_fail"].mean()),
            "accuracy": float((gdf["fail"] == gdf["pred_fail"]).mean()),
            "false_positive_rate_of_group": fp_rate,
            "false_negative_rate_of_group": fn_rate,
            "mae": float(gdf["abs_err"].mean()),
            "mean_score": float(gdf["score"].mean()),
            "mean_pred_score": float(gdf["pred_score"].mean()),
        })
    pd.DataFrame(err_rows).to_csv(TV2_DIR / "diagnostics" / "error_analysis.csv", index=False)

    # 9. Figures in report/TV2/charts/
    plot_tree_diagram(best_dt, FEATURES, REPORT_DIR / "tree_diagram.png", max_depth=3)
    plot_feature_importance(imp_df, REPORT_DIR / "feature_importance.png")
    curve_df = plot_pr_and_threshold(
        yc_va, pf_va_rf, best_rf_thr, tv1_val_m["p_fail"].to_numpy(), REPORT_DIR / "pr_curve.png"
    )
    curve_df.to_csv(TV2_DIR / "diagnostics" / "threshold_curve_val.csv", index=False)

    # 10. Save models via joblib + metadata
    dt_bundle = {
        "model": best_dt,
        "features": FEATURES,
        "threshold": best_dt_thr,
        "gini_scale": best_dt.gini_scale_,
        "mse_scale": best_dt.mse_scale_,
        "params": {
            "max_depth": best_dt.max_depth,
            "min_samples_split": best_dt.min_samples_split,
            "min_samples_leaf": best_dt.min_samples_leaf,
            "w_clf": best_dt.w_clf,
            "w_reg": best_dt.w_reg,
            "random_state": best_dt.random_state,
        },
    }
    rf_bundle = {
        "model": best_rf,
        "features": FEATURES,
        "threshold": best_rf_thr,
        "gini_scale": best_rf.gini_scale_,
        "mse_scale": best_rf.mse_scale_,
        "params": best_rf.get_params(),
    }
    dt_joblib = MODELS_DIR / "dt_multitask.joblib"
    rf_joblib = MODELS_DIR / "rf_multitask.joblib"
    joblib.dump(dt_bundle, dt_joblib)
    joblib.dump(rf_bundle, rf_joblib)

    # 11. Run metadata + requirements.txt
    run_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
        "seeds": {"main_seed": MAIN_SEED, "multi_seeds": MULTI_SEEDS},
        "code_hashes_sha256": {
            "multitask_tree.py": sha256_file(Path(__file__).with_name("multitask_tree.py")),
            "run_tv2.py": sha256_file(Path(__file__)),
        },
        "data_hashes_sha256": {
            "features_labels.csv": data_summary["input_sha256"],
            "tv1_rf_predictions.csv": data_summary["tv1_predictions_sha256"],
        },
        "selected_models": {
            "DT_multitask": {
                "params": dt_bundle["params"],
                "threshold": best_dt_thr,
                "train_time_sec": float(best_dt_row["train_time_sec"]),
                "model_size_bytes": int(dt_joblib.stat().st_size),
            },
            "RF_multitask": {
                "params": rf_bundle["params"],
                "threshold": best_rf_thr,
                "train_time_sec": float(best_rf_row["train_time_sec"]),
                "predict_time_val_test_sec": float(predict_sec),
                "predict_ms_per_sample": float(predict_sec * 1000.0 / (len(val_df) + len(test_df))),
                "model_size_bytes": int(rf_joblib.stat().st_size),
            },
        },
        "tuning_summary": {
            "method": "grid_search_on_fixed_temporal_validation",
            "total_configs_evaluated": int(len(tuning_df)),
            "dt_configs": int((tuning_df["model_family"] == "DT_multitask").sum()),
            "rf_configs": int((tuning_df["model_family"] == "RF_multitask").sum()),
            "selection_metric": "Validation F1 (fail=1) desc, tie-break MAE asc",
        },
    }
    (TV2_DIR / "metadata" / "run_metadata.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    req_lines = [
        f"numpy=={np.__version__}",
        f"pandas=={pd.__version__}",
        f"scikit-learn=={sklearn.__version__}",
        f"matplotlib=={matplotlib.__version__}",
        f"joblib=={joblib.__version__}",
    ]
    (BASE_DIR / "requirements.txt").write_text("\n".join(req_lines) + "\n", encoding="utf-8")

    print("=== TV2 EXPERIMENT COMPLETE ===")
    print("Winning DT:", best_dt_key, f"thr={best_dt_thr:.4f}")
    print("Winning RF:", best_rf_key, f"thr={best_rf_thr:.4f}")
    print("\n--- TEST METRICS COMPARISON ---")
    print(metrics_df.query("split == 'Test'")[["model", "f1", "recall", "precision", "pr_auc", "roc_auc", "mae", "rmse", "r2"]].to_string(index=False))
    print("\n--- MULTI-SEED RF_multitask (mean ± std) ---")
    print(ms_out.tail(2)[["seed", "test_f1", "test_recall", "test_pr_auc", "test_mae", "test_rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()
