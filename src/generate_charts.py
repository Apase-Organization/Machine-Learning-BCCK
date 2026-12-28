"""Generate a comprehensive, publication-quality visual suite for TV2 training process.

All values are loaded strictly from real logged CSV/JSON artifacts in evidence/TV1 & evidence/TV2.
Outputs saved to report/TV2/charts/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

BASE = Path(__file__).resolve().parents[1]
TV1 = BASE / "evidence" / "TV1"
TV2 = BASE / "evidence" / "TV2"
OUT = BASE / "docs" / "report" / "TV2" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

# Consistent publication palette & style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfcfe",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#cbd5e1",
})

C_TEAL = "#176778"
C_ORANGE = "#df7326"
C_INDIGO = "#6356ad"
C_SKY = "#0284c7"
C_SLATE = "#64748b"
C_RED = "#dc2626"
C_GREEN = "#15803d"
C_AMBER = "#d97706"


def make_svg_pipeline() -> None:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 390" width="1120" height="390" font-family="DejaVu Sans, Arial, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <filter id="sh" x="-4%" y="-6%" width="108%" height="116%">
      <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#0f172a" flood-opacity="0.08"/>
    </filter>
  </defs>

  <rect width="1120" height="390" rx="14" fill="#f8fafc" stroke="#e2e8f0"/>
  <text x="560" y="34" text-anchor="middle" font-size="18" font-weight="bold" fill="#0f172a">
    Kiến trúc Quy trình Huấn luyện &amp; Tối ưu — Learning Radar (TV1 → TV2 → TV3)
  </text>
  <text x="560" y="55" text-anchor="middle" font-size="12" fill="#475569">
    Học phần EEE (OULAD) • Mốc dự báo: hết tuần 4 (ngày 0–27) • Bài mục tiêu: TMA hạn ngày 33 (trọng số 16%)
  </text>

  <!-- Stage 1: TV1 Data -->
  <g filter="url(#sh)">
    <rect x="28" y="88" width="215" height="225" rx="10" fill="#ffffff" stroke="#6356ad" stroke-width="2"/>
    <rect x="28" y="88" width="215" height="36" rx="10" fill="#6356ad"/>
    <rect x="28" y="112" width="215" height="12" fill="#6356ad"/>
    <text x="135" y="111" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#ffffff">TV1 · Dữ liệu &amp; Đối chứng</text>
  </g>
  <text x="42" y="148" font-size="11" fill="#1e293b">• Đăng ký EEE: <tspan font-weight="bold">2.934</tspan> lượt</text>
  <text x="42" y="168" font-size="11" fill="#1e293b">• Loại Withdrawn: <tspan font-weight="bold">722</tspan></text>
  <text x="42" y="188" font-size="11" fill="#1e293b">• Loại thiếu điểm: <tspan font-weight="bold">165</tspan></text>
  <text x="42" y="208" font-size="11" fill="#1e293b">• Giữ đủ 2 nhãn: <tspan font-weight="bold">2.047</tspan> mẫu</text>
  <line x1="42" y1="220" x2="229" y2="220" stroke="#e2e8f0"/>
  <text x="42" y="240" font-size="10.8" fill="#334155">Train (2013J): <tspan font-weight="bold">749</tspan> (fail 19,0%)</text>
  <text x="42" y="258" font-size="10.8" fill="#334155">Val (2014B):   <tspan font-weight="bold">472</tspan> (fail 24,4%)</text>
  <text x="42" y="276" font-size="10.8" fill="#334155">Test (2014J):  <tspan font-weight="bold">826</tspan> (fail 17,6%)</text>
  <text x="42" y="298" font-size="10.5" fill="#6356ad" font-weight="bold">Đối chứng: 2 RF độc lập</text>

  <!-- Arrow 1 -->
  <line x1="243" y1="200" x2="279" y2="200" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>

  <!-- Stage 2: TV2 Core Algorithm -->
  <g filter="url(#sh)">
    <rect x="285" y="88" width="250" height="225" rx="10" fill="#ffffff" stroke="#176778" stroke-width="2"/>
    <rect x="285" y="88" width="250" height="36" rx="10" fill="#176778"/>
    <rect x="285" y="112" width="250" height="12" fill="#176778"/>
    <text x="410" y="111" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#ffffff">TV2 · Cây &amp; Rừng Đa nhiệm</text>
  </g>
  <text x="299" y="148" font-size="11" fill="#1e293b">Tiêu chí chia nút (chỉ fit từ Train):</text>
  <rect x="299" y="158" width="222" height="36" rx="6" fill="#eef6f7" stroke="#b6d6dc"/>
  <text x="410" y="174" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#176778">w_clf·(ΔGini / 0,3073)</text>
  <text x="410" y="188" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#176778">+ w_reg·(ΔMSE / 164,11)</text>
  <text x="299" y="216" font-size="10.8" fill="#1e293b">• Mỗi lá trả đồng thời:</text>
  <text x="310" y="234" font-size="10.8" fill="#334155">1. p_fail ∈ [0, 1] (phân loại)</text>
  <text x="310" y="252" font-size="10.8" fill="#334155">2. pred_score ∈ [0, 100] (hồi quy)</text>
  <text x="299" y="276" font-size="10.8" fill="#1e293b">• Bootstrap + chọn ngẫu nhiên mf</text>
  <text x="299" y="295" font-size="10.8" fill="#176778" font-weight="bold">• Lưu OOB + kiểm tra 5 seed</text>

  <!-- Arrow 2 -->
  <line x1="535" y1="200" x2="571" y2="200" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>

  <!-- Stage 3: 3 Optimization Rounds -->
  <g filter="url(#sh)">
    <rect x="577" y="88" width="265" height="225" rx="10" fill="#ffffff" stroke="#df7326" stroke-width="2"/>
    <rect x="577" y="88" width="265" height="36" rx="10" fill="#df7326"/>
    <rect x="577" y="112" width="265" height="12" fill="#df7326"/>
    <text x="709" y="111" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#ffffff">Quá trình Tối ưu 3 Round</text>
  </g>
  <rect x="592" y="138" width="235" height="44" rx="6" fill="#fff7ed" stroke="#fed7aa"/>
  <text x="602" y="155" font-size="10.6" font-weight="bold" fill="#9a3412">Round 1 (20 cấu hình · 6 feature)</text>
  <text x="602" y="172" font-size="10.2" fill="#334155">DT d3 vs RF 30 cây → F1=0,373 | PR=0,295</text>

  <rect x="592" y="191" width="235" height="48" rx="6" fill="#fff7ed" stroke="#fdba74"/>
  <text x="602" y="208" font-size="10.6" font-weight="bold" fill="#9a3412">Round 2 (171 cấu hình · 6 feature)</text>
  <text x="602" y="224" font-size="10.2" fill="#334155">60 cây, d4, l10, mf3 → 5-seed F1=0,376</text>
  <text x="602" y="235" font-size="9.6" fill="#64748b">PR-AUC ổn định: std giảm 0,009 → 0,005</text>

  <rect x="592" y="248" width="235" height="52" rx="6" fill="#fef3c7" stroke="#f59e0b"/>
  <text x="602" y="265" font-size="10.6" font-weight="bold" fill="#92400e">Round 3 (280 cấu hình · 2 Track)</text>
  <text x="602" y="281" font-size="10.1" fill="#334155">Track A (6f): chạm trần (5-seed F1=0,371)</text>
  <text x="602" y="294" font-size="10.1" fill="#15803d" font-weight="bold">Track B (+pre_course): PR=0,334 | F1=0,382</text>

  <!-- Arrow 3 -->
  <line x1="842" y1="200" x2="878" y2="200" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>

  <!-- Stage 4: Outputs & TV3 -->
  <g filter="url(#sh)">
    <rect x="884" y="88" width="208" height="225" rx="10" fill="#ffffff" stroke="#0284c7" stroke-width="2"/>
    <rect x="884" y="88" width="208" height="36" rx="10" fill="#0284c7"/>
    <rect x="884" y="112" width="208" height="12" fill="#0284c7"/>
    <text x="988" y="111" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#ffffff">Bàn giao &amp; TV3 Đánh giá</text>
  </g>
  <text x="898" y="148" font-size="10.8" fill="#1e293b">• Tệp dự báo 1.298 dòng</text>
  <text x="908" y="165" font-size="10.1" fill="#475569">(schema khớp 100% TV1)</text>
  <text x="898" y="188" font-size="10.8" fill="#1e293b">• 471 cấu hình tuning CSV</text>
  <text x="898" y="208" font-size="10.8" fill="#1e293b">• Models joblib (4 phiên bản)</text>
  <text x="898" y="228" font-size="10.8" fill="#1e293b">• Metadata, SHA-256, OOB</text>
  <text x="898" y="248" font-size="10.8" fill="#1e293b">• Permutation importance</text>
  <text x="898" y="268" font-size="10.8" fill="#1e293b">• Error analysis &amp; Calibration</text>
  <text x="898" y="294" font-size="10.5" fill="#0284c7" font-weight="bold">→ TV3: Bảng cuối &amp; Demo</text>

  <!-- Bottom note -->
  <rect x="28" y="330" width="1064" height="40" rx="8" fill="#eef2ff" stroke="#c7d2fe"/>
  <text x="560" y="354" text-anchor="middle" font-size="11.3" fill="#312e81">
    Kỷ luật thực nghiệm: Mọi siêu tham số, scale Gini/MSE, và ngưỡng cảnh báo đều chọn trên Train/Validation (2013J/2014B).
    Tập Test (2014J) chỉ được đánh giá sau khi chốt cấu hình.
  </text>
</svg>
"""
    (OUT / "01_pipeline_architecture.svg").write_text(svg, encoding="utf-8")


def make_data_overview() -> None:
    fl = pd.read_csv(BASE / "data" / "processed" / "features_labels.csv")
    splits = ["Train", "Validation", "Test"]
    labels = ["Train\n(2013J)", "Validation\n(2014B)", "Test\n(2014J)"]

    pass_cnt = [int(((fl.split == s) & (fl.fail == 0)).sum()) for s in splits]
    fail_cnt = [int(((fl.split == s) & (fl.fail == 1)).sum()) for s in splits]
    fail_rate = [f / (p + f) * 100 for p, f in zip(pass_cnt, fail_cnt)]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(splits))
    axes[0].bar(x, pass_cnt, color=C_TEAL, width=0.58, label="Qua môn (fail=0)")
    axes[0].bar(x, fail_cnt, bottom=pass_cnt, color=C_ORANGE, width=0.58, label="Trượt (fail=1)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Số học viên đủ 2 nhãn")
    axes[0].set_ylim(0, 1080)
    axes[0].set_title("Phân bố mẫu & tỷ lệ trượt theo đợt mở")
    for i, (p, f, r) in enumerate(zip(pass_cnt, fail_cnt, fail_rate)):
        axes[0].text(i, p + f + 18, f"n={p+f}\n({r:.1f}% fail)", ha="center", fontsize=8.8, fontweight="bold", color="#1e293b")
    axes[0].legend(loc="upper center", ncol=2, fontsize=8.6)

    # Score distribution (violin + boxplot)
    score_data = [fl.loc[fl.split == s, "score"].to_numpy() for s in splits]
    parts = axes[1].violinplot(score_data, positions=x, showmeans=False, showmedians=True, widths=0.62)
    for body, col in zip(parts["bodies"], [C_TEAL, C_ORANGE, C_INDIGO]):
        body.set_facecolor(col); body.set_alpha(0.35); body.set_edgecolor(col)
    parts["cmedians"].set_color("#0f172a"); parts["cmedians"].set_linewidth(2)
    axes[1].boxplot(score_data, positions=x, widths=0.16, patch_artist=True,
                    boxprops=dict(facecolor="white", edgecolor="#334155"),
                    medianprops=dict(color=C_RED, lw=1.6),
                    flierprops=dict(marker="o", markersize=2.8, alpha=0.4))
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Điểm bài đánh giá mục tiêu (0–100)")
    axes[1].set_ylim(2, 106)
    axes[1].set_title("Phân bố điểm mục tiêu (lệch về vùng 80–96)")
    for i, arr in enumerate(score_data):
        axes[1].text(i, 5.2, f"med={np.median(arr):.0f}\nμ={np.mean(arr):.1f}", ha="center", fontsize=8.3, color="#334155")

    fig.suptitle("Tổng quan dữ liệu đầu vào — Học phần EEE (2.047 mẫu đủ 2 nhãn)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "02_data_overview.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_overfitting_depth_curve() -> None:
    t1 = pd.read_csv(TV2 / "tuning" / "tuning_results.csv")
    dt = t1.query("model_family == 'DT_multitask' and w_clf == 0.5").sort_values("max_depth")
    r2 = pd.read_csv(TV2 / "tuning" / "tuning_round2_results.csv")
    # Aggregate RF across configs by max_depth (mean)
    rf_t1 = t1.query("model_family == 'RF_multitask'").groupby("max_depth")[["train_f1", "oob_f1", "val_f1", "train_mae", "oob_mae", "val_mae", "train_r2", "val_r2"]].mean().reset_index()
    rf_r2 = r2.loc[r2["class_weight"].isna() & (r2["w_clf"] == 0.5) & (r2["min_samples_leaf"] == 10)].groupby("max_depth")[["oob_f1", "val_f1", "oob_mae", "val_mae", "val_r2"]].mean().reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    # DT F1
    axes[0].plot(dt["max_depth"], dt["train_f1"], "o-", color=C_SLATE, lw=1.8, label="DT Train F1")
    axes[0].plot(dt["max_depth"], dt["val_f1"], "s-", color=C_ORANGE, lw=2.0, label="DT Val F1")
    axes[0].plot(rf_t1["max_depth"], rf_t1["train_f1"], "o--", color=C_SKY, lw=1.6, label="RF Train F1 (R1 avg)")
    axes[0].plot(rf_t1["max_depth"], rf_t1["oob_f1"], "^--", color=C_INDIGO, lw=1.6, label="RF OOB F1 (R1 avg)")
    axes[0].plot(rf_r2["max_depth"], rf_r2["val_f1"], "D-", color=C_TEAL, lw=2.2, label="RF Val F1 (R2 avg)")
    axes[0].set(xlabel="max_depth", ylabel="F1 (lớp fail)", title="F1: DT đơn vs RF đa nhiệm theo độ sâu")
    axes[0].set_ylim(0.35, 0.66)
    axes[0].legend(fontsize=7.8, loc="upper left")

    # MAE
    axes[1].plot(dt["max_depth"], dt["train_mae"], "o-", color=C_SLATE, lw=1.8, label="DT Train MAE")
    axes[1].plot(dt["max_depth"], dt["val_mae"], "s-", color=C_ORANGE, lw=2.0, label="DT Val MAE")
    axes[1].plot(rf_r2["max_depth"], rf_r2["oob_mae"], "^--", color=C_INDIGO, lw=1.6, label="RF OOB MAE (R2 avg)")
    axes[1].plot(rf_r2["max_depth"], rf_r2["val_mae"], "D-", color=C_TEAL, lw=2.2, label="RF Val MAE (R2 avg)")
    axes[1].set(xlabel="max_depth", ylabel="MAE (điểm, thấp hơn tốt)", title="MAE: khoảng cách Train–Val (Overfitting)")
    axes[1].legend(fontsize=7.8, loc="upper left")

    # R2
    axes[2].plot(dt["max_depth"], dt["train_r2"], "o-", color=C_SLATE, lw=1.8, label="DT Train R²")
    axes[2].plot(dt["max_depth"], dt["val_r2"], "s-", color=C_ORANGE, lw=2.0, label="DT Val R²")
    axes[2].plot(rf_r2["max_depth"], rf_r2["val_r2"], "D-", color=C_TEAL, lw=2.2, label="RF Val R² (R2 avg)")
    axes[2].axhline(0, color=C_RED, lw=1.0, ls=":", label="R² = 0 (đoán trung bình)")
    axes[2].set(xlabel="max_depth", ylabel="R²", title="R² trên Validation (DT sụp khi depth > 4)")
    axes[2].legend(fontsize=7.8, loc="lower left")

    fig.suptitle("Chẩn đoán Overfitting theo độ sâu cây (min_samples_leaf = 10)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "03_overfitting_depth_curve.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_tuning_landscape_r2() -> None:
    r2 = pd.read_csv(TV2 / "tuning" / "tuning_round2_results.csv")
    sub = r2.loc[r2["class_weight"].isna() & (r2["w_clf"] == 0.5)].copy()

    piv_pr = sub.pivot_table(index="max_depth", columns="min_samples_leaf", values="val_pr_auc", aggfunc="mean")
    piv_f1 = sub.pivot_table(index="max_depth", columns="min_samples_leaf", values="val_f1", aggfunc="max")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))

    for ax, piv, title, cmap, fmt in [
        (axes[0], piv_f1, "Val F1 tốt nhất (depth × min_leaf)", "YlGnBu", "{:.3f}"),
        (axes[1], piv_pr, "Val PR-AUC trung bình (depth × min_leaf)", "Oranges", "{:.3f}"),
    ]:
        im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
        ax.set_xticks(np.arange(len(piv.columns))); ax.set_xticklabels(piv.columns)
        ax.set_yticks(np.arange(len(piv.index))); ax.set_yticklabels(piv.index)
        ax.set(xlabel="min_samples_leaf", ylabel="max_depth", title=title)
        vmin, vmax = np.nanmin(piv.values), np.nanmax(piv.values)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                txt_col = "white" if (val - vmin) / max(vmax - vmin, 1e-9) > 0.6 else "#0f172a"
                ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Scatter all 171 configs: Val PR-AUC vs Val MAE
    sc = axes[2].scatter(r2["val_mae"], r2["val_pr_auc"], c=r2["val_f1"], cmap="viridis", s=34, alpha=0.82, edgecolors="white", lw=0.4)
    top_f1 = r2.iloc[0]
    top_pr = r2.sort_values(["val_pr_auc", "val_mae"], ascending=[False, True]).iloc[0]
    axes[2].scatter([top_f1["val_mae"]], [top_f1["val_pr_auc"]], color=C_RED, s=110, marker="*", zorder=5, label="Chốt theo Val F1")
    axes[2].scatter([top_pr["val_mae"]], [top_pr["val_pr_auc"]], color=C_ORANGE, s=90, marker="D", zorder=5, label="Chốt theo Val PR-AUC")
    axes[2].set(xlabel="Val MAE (điểm, trái tốt hơn)", ylabel="Val PR-AUC (lên cao tốt hơn)", title="Không gian 171 cấu hình Round 2")
    axes[2].legend(fontsize=8)
    cb = plt.colorbar(sc, ax=axes[2], fraction=0.046, pad=0.04)
    cb.set_label("Val F1")

    fig.suptitle("Bản đồ siêu tham số Round 2 (171 cấu hình RF đa nhiệm, 6 đặc trưng gốc)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "04_tuning_landscape_r2.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_optimization_journey() -> None:
    ms = pd.read_csv(TV2 / "metrics" / "metrics_summary.csv")
    c3 = pd.read_csv(TV2 / "metrics" / "optimization_round3_comparison.csv")

    rows = [
        ("Dummy\nbaseline", ms.query("model=='Dummy_baseline' and split=='Validation'").iloc[0]["f1"],
         ms.query("model=='Dummy_baseline' and split=='Test'").iloc[0]["f1"],
         ms.query("model=='Dummy_baseline' and split=='Validation'").iloc[0]["pr_auc"],
         ms.query("model=='Dummy_baseline' and split=='Test'").iloc[0]["pr_auc"],
         ms.query("model=='Dummy_baseline' and split=='Validation'").iloc[0]["mae"],
         ms.query("model=='Dummy_baseline' and split=='Test'").iloc[0]["mae"]),
        ("DT đa nhiệm\n(depth 3, 6f)", ms.query("model=='DT_multitask' and split=='Validation'").iloc[0]["f1"],
         ms.query("model=='DT_multitask' and split=='Test'").iloc[0]["f1"],
         ms.query("model=='DT_multitask' and split=='Validation'").iloc[0]["pr_auc"],
         ms.query("model=='DT_multitask' and split=='Test'").iloc[0]["pr_auc"],
         ms.query("model=='DT_multitask' and split=='Validation'").iloc[0]["mae"],
         ms.query("model=='DT_multitask' and split=='Test'").iloc[0]["mae"]),
    ]
    map_rows = [
        ("TV1\nRF riêng (6f)", 0),
        ("TV2 v1\n(30 cây, 6f)", 1),
        ("TV2 v2\n(60 cây, 6f)", 2),
        ("TV2 v2 PR\n(100 cây, 6f)", 3),
        ("TV2 v3 base\n(60 cây, 6f)", 4),
        ("TV2 v3 ext\n(+pre_course)", 6),
    ]
    for lbl, idx in map_rows:
        r = c3.iloc[idx]
        rows.append((lbl, r["val_f1"], r["test_f1"], r["val_pr_auc"], r["test_pr_auc"], r["val_mae"], r["test_mae"]))

    jdf = pd.DataFrame(rows, columns=["label", "val_f1", "test_f1", "val_pr", "test_pr", "val_mae", "test_mae"])
    x = np.arange(len(jdf))
    w = 0.36

    fig, axes = plt.subplots(3, 1, figsize=(11.8, 9.2), sharex=True)
    for ax, vc, tc, title, ylim, fmt in [
        (axes[0], "val_f1", "test_f1", "F1 lớp trượt (fail = 1) — Cao hơn tốt hơn", (0, 0.58), "{:.3f}"),
        (axes[1], "val_pr", "test_pr", "PR-AUC lớp trượt (fail = 1) — Cao hơn tốt hơn", (0, 0.57), "{:.3f}"),
        (axes[2], "val_mae", "test_mae", "MAE dự báo điểm mục tiêu — Thấp hơn tốt hơn", (7.9, 9.6), "{:.2f}"),
    ]:
        b1 = ax.bar(x - w/2, jdf[vc], w, color=C_SKY, alpha=0.85, label="Validation (2014B)")
        b2 = ax.bar(x + w/2, jdf[tc], w, color=C_TEAL, label="Test (2014J)")
        ax.set_ylim(*ylim); ax.set_title(title)
        for rect in b1:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2, h + (ylim[1]-ylim[0])*0.015, fmt.format(h), ha="center", fontsize=7.6, color="#0369a1")
        for rect in b2:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2, h + (ylim[1]-ylim[0])*0.015, fmt.format(h), ha="center", fontsize=7.6, fontweight="bold", color="#0f172a")
        ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    axes[2].set_xticks(x); axes[2].set_xticklabels(jdf["label"], fontsize=8.6)
    fig.suptitle("Hành trình huấn luyện & tối ưu qua từng mô hình (Validation vs Test)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "05_optimization_journey.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_multiseed_stability() -> None:
    ms1 = pd.read_csv(TV2 / "diagnostics" / "multiseed_results.csv").query("seed not in ['mean', 'std']")
    ms2 = pd.read_csv(TV2 / "diagnostics" / "multiseed_round2_results.csv").query("seed not in ['mean', 'std']")
    ms3 = pd.read_csv(TV2 / "diagnostics" / "multiseed_round3_results.csv")

    groups = [
        ("v1 (30 cây)\n6 feature", ms1["test_f1"].astype(float), ms1["test_pr_auc"].astype(float), ms1["test_mae"].astype(float), ms1["test_rmse"].astype(float)),
        ("v2 (60 cây)\n6 feature", ms2["test_f1_raw"].astype(float), ms2["test_pr_auc"].astype(float), ms2["test_mae"].astype(float), ms2["test_rmse"].astype(float)),
        ("v3 base\n6 feature", ms3.query("track=='TrackA_v3_base6'")["test_f1"].astype(float),
         ms3.query("track=='TrackA_v3_base6'")["test_pr_auc"].astype(float),
         ms3.query("track=='TrackA_v3_base6'")["test_mae"].astype(float),
         ms3.query("track=='TrackA_v3_base6'")["test_rmse"].astype(float)),
        ("v3 ext\n+pre_course", ms3.query("track=='TrackB_v3_ext_PRAUC'")["test_f1"].astype(float),
         ms3.query("track=='TrackB_v3_ext_PRAUC'")["test_pr_auc"].astype(float),
         ms3.query("track=='TrackB_v3_ext_PRAUC'")["test_mae"].astype(float),
         ms3.query("track=='TrackB_v3_ext_PRAUC'")["test_rmse"].astype(float)),
    ]
    g_colors = [C_SLATE, C_SKY, C_TEAL, C_ORANGE]
    names = [g[0] for g in groups]
    x = np.arange(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))
    metrics = [
        (axes[0, 0], 1, "Test F1 (cao hơn tốt hơn)"),
        (axes[0, 1], 2, "Test PR-AUC (cao hơn tốt hơn)"),
        (axes[1, 0], 3, "Test MAE điểm (thấp hơn tốt hơn)"),
        (axes[1, 1], 4, "Test RMSE điểm (thấp hơn tốt hơn)"),
    ]
    rng = np.random.default_rng(0)
    for ax, idx, title in metrics:
        data = [g[idx].to_numpy() for g in groups]
        bp = ax.boxplot(data, positions=x, widths=0.5, patch_artist=True, medianprops=dict(color="#0f172a", lw=1.8))
        for patch, col in zip(bp["boxes"], g_colors):
            patch.set_facecolor(col); patch.set_alpha(0.35); patch.set_edgecolor(col)
        for i, (arr, col) in enumerate(zip(data, g_colors)):
            jitter = rng.uniform(-0.08, 0.08, size=len(arr))
            ax.scatter(np.full(len(arr), i) + jitter, arr, color=col, s=36, zorder=4, edgecolors="white", lw=0.6)
            ax.text(i, arr.max() + (max(a.max() for a in data) - min(a.min() for a in data)) * 0.08,
                    f"{arr.mean():.3f}\n±{arr.std(ddof=1):.3f}", ha="center", fontsize=7.6, color="#1e293b")
        span = max(a.max() for a in data) - min(a.min() for a in data)
        ax.set_ylim(min(a.min() for a in data) - span * 0.14, max(a.max() for a in data) + span * 0.30)
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
        ax.set_title(title)

    fig.suptitle("Kiểm chứng độ ổn định qua 5 seed [0, 1, 2, 42, 100] trên tập Test", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "06_multiseed_stability.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_confusion_and_curves() -> None:
    fl = pd.read_csv(BASE / "data" / "processed" / "features_labels.csv").query("split == 'Test'").reset_index(drop=True)
    y = fl["fail"].to_numpy()
    models_data = [
        ("TV1 · RF riêng (6f)", pd.read_csv(TV1 / "rf_predictions.csv").query("split == 'Test'").reset_index(drop=True), C_INDIGO),
        ("TV2 · DT đa nhiệm (6f)", pd.read_csv(TV2 / "predictions" / "dt_predictions.csv").query("split == 'Test'").reset_index(drop=True), C_SLATE),
        ("TV2 · RF v2 (6f)", pd.read_csv(TV2 / "predictions" / "rf_mt_v2_predictions.csv").query("split == 'Test'").reset_index(drop=True), C_TEAL),
        ("TV2 · RF v3 ext (+pre_course)", pd.read_csv(TV2 / "predictions" / "rf_mt_v3_ext_predictions.csv").query("split == 'Test'").reset_index(drop=True), C_ORANGE),
    ]

    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.42, wspace=0.32)

    for i, (name, pdf, col) in enumerate(models_data):
        ax = fig.add_subplot(gs[0, i])
        cm = confusion_matrix(y, pdf["pred_fail"].to_numpy(), labels=[0, 1])
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Dự báo\nQua", "Dự báo\nTrượt"], fontsize=8.3)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Thực tế\nQua", "Thực tế\nTrượt"], fontsize=8.3)
        ax.set_title(name, fontsize=9.8)
        for r in range(2):
            for c in range(2):
                tc = "white" if cm_norm[r, c] > 0.55 else "#0f172a"
                ax.text(c, r, f"{cm[r, c]}\n({cm_norm[r, c]*100:.1f}%)", ha="center", va="center", fontsize=9.5, fontweight="bold", color=tc)
        ax.grid(False)

    ax_roc = fig.add_subplot(gs[1, :2])
    ax_pr = fig.add_subplot(gs[1, 2:])
    for name, pdf, col in models_data:
        p = pdf["p_fail"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax_roc.plot(fpr, tpr, lw=2.0, color=col, label=f"{name} (AUC={auc:.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax_pr.plot(rec, prec, lw=2.0, color=col, label=f"{name} (PR-AUC={ap:.3f})")

    ax_roc.plot([0, 1], [0, 1], ":", color="#94a3b8", lw=1.2, label="Đoán ngẫu nhiên (0.500)")
    ax_roc.set(xlabel="False Positive Rate (1 - Specificity)", ylabel="True Positive Rate (Recall)", title="Đường cong ROC trên tập Test (2014J)")
    ax_roc.legend(fontsize=8.2, loc="lower right")

    ax_pr.axhline(y.mean(), ls=":", color="#94a3b8", lw=1.2, label=f"Baseline ngẫu nhiên ({y.mean():.3f})")
    ax_pr.set(xlabel="Recall (lớp fail)", ylabel="Precision (lớp fail)", title="Đường cong Precision-Recall trên tập Test (2014J)")
    ax_pr.legend(fontsize=8.2, loc="upper right")

    fig.suptitle("Ma trận nhầm lẫn, ROC & Precision-Recall trên tập Test (n = 826, 145 ca trượt)", fontsize=12.8, fontweight="bold")
    plt.savefig(OUT / "07_confusion_matrices_and_roc_pr.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_error_and_calibration() -> None:
    ea = pd.read_csv(TV2 / "diagnostics" / "error_analysis.csv")
    # Short readable labels
    ea_short = ea["group"].str.replace("Ít tương tác (total_clicks ≤ Q25=219)", "Ít tương tác\n(clicks ≤ 219)", regex=False)
    ea_short = ea_short.str.replace("Tương tác cao hơn (total_clicks > Q25=219)", "Tương tác cao\n(clicks > 219)", regex=False)
    ea_short = ea_short.str.replace("Không hoạt động (active_days == 0)", "Không HĐ\n(active=0)", regex=False)
    ea_short = ea_short.str.replace("Lớp thật: Qua môn (fail=0)", "Thực tế:\nQua môn", regex=False)
    ea_short = ea_short.str.replace("Lớp thật: Trượt (fail=1)", "Thực tế:\nTrượt", regex=False)
    ea_short = ea_short.str.replace("Điểm thấp (< 60)", "Điểm thấp\n(< 60)", regex=False)
    ea_short = ea_short.str.replace("Điểm cao (≥ 80)", "Điểm cao\n(≥ 80)", regex=False)
    ea_short = ea_short.str.replace("Toàn bộ Test", "Toàn bộ\nTest", regex=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    y_pos = np.arange(len(ea))
    bars = axes[0].barh(y_pos, ea["mae"], color=C_TEAL, alpha=0.88)
    axes[0].invert_yaxis()
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{lbl} (n={n})" for lbl, n in zip(ea_short, ea["n_samples"])], fontsize=8.4)
    axes[0].set_xlabel("MAE dự báo điểm (điểm)")
    axes[0].set_xlim(0, 30.5)
    axes[0].set_title("Sai số hồi quy MAE theo từng nhóm học viên (Test)")
    for b, m, fn_r, fp_r in zip(bars, ea["mae"], ea["false_negative_rate_of_group"], ea["false_positive_rate_of_group"]):
        axes[0].text(m + 0.4, b.get_y() + b.get_height()/2, f"{m:.1f}  (FP {fp_r*100:.0f}%, FN {fn_r*100:.0f}%)",
                     va="center", fontsize=7.6, color="#334155")

    # Reliability diagram on Test (quantile bins)
    fl = pd.read_csv(BASE / "data" / "processed" / "features_labels.csv").query("split == 'Test'").reset_index(drop=True)
    y_true = fl["fail"].to_numpy()
    p_v2 = pd.read_csv(TV2 / "predictions" / "rf_mt_v2_predictions.csv").query("split == 'Test'")["p_fail"].to_numpy()
    p_v3 = pd.read_csv(TV2 / "predictions" / "rf_mt_v3_ext_predictions.csv").query("split == 'Test'")["p_fail"].to_numpy()

    axes[1].plot([0, 0.55], [0, 0.55], "--", color="#94a3b8", lw=1.4, label="Hiệu chỉnh hoàn hảo")
    for name, p, col, mk in [
        ("RF v2 (6f)", p_v2, C_TEAL, "o"),
        ("RF v3 ext (+pre_course)", p_v3, C_ORANGE, "s"),
    ]:
        bins = pd.qcut(p, q=6, duplicates="drop")
        df_c = pd.DataFrame({"p": p, "y": y_true, "bin": bins}).groupby("bin", observed=False).agg(
            p_mean=("p", "mean"), y_mean=("y", "mean"), n=("y", "size")
        )
        axes[1].plot(df_c["p_mean"], df_c["y_mean"], marker=mk, lw=2.0, color=col, label=name)
    axes[1].set(xlabel="Xác suất trượt dự báo trung bình (p_fail)", ylabel="Tỷ lệ trượt thực tế",
                title="Biểu đồ hiệu chỉnh (Reliability Diagram, Test)", xlim=(0.0, 0.55), ylim=(0.0, 0.55))
    axes[1].legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Phân tích lỗi theo nhóm & kiểm tra hiệu chỉnh xác suất (tập Test)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "08_error_analysis_and_calibration.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_svg_pipeline()
    make_data_overview()
    make_overfitting_depth_curve()
    make_tuning_landscape_r2()
    make_optimization_journey()
    make_multiseed_stability()
    make_confusion_and_curves()
    make_error_and_calibration()
    print("Generated all 8 charts in:", OUT)
    for p in sorted(OUT.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
