"""Multi-task Decision Tree and Random Forest for Learning Radar (Member 2).

Simultaneously predicts:
  - Binary classification: fail probability p_fail in [0, 1]
  - Regression: target assessment score pred_score in [0, 100]

Each internal node chooses the split maximizing:
    w_clf * (Gini_gain / gini_scale) + w_reg * (MSE_gain / mse_scale)
where gini_scale and mse_scale are computed from the Train set only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class _Node:
    is_leaf: bool
    n_samples: int
    p_fail: float
    pred_score: float
    gini: float
    mse: float
    depth: int
    feature_idx: Optional[int] = None
    threshold: Optional[float] = None
    gain: float = 0.0
    left: Optional["_Node"] = None
    right: Optional["_Node"] = None


def _resolve_max_features(max_features: Optional[Union[int, float, str]], n_features: int) -> int:
    if max_features is None or max_features == "all":
        return n_features
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if max_features == "log2":
            return max(1, int(np.log2(n_features)))
        raise ValueError(f"Unsupported max_features string: {max_features}")
    if isinstance(max_features, float):
        return max(1, min(n_features, int(np.ceil(max_features * n_features))))
    return max(1, min(n_features, int(max_features)))


class MultiTaskDecisionTree:
    """Single multi-task decision tree minimizing weighted normalized Gini + MSE."""

    def __init__(
        self,
        max_depth: Optional[int] = 4,
        min_samples_split: int = 2,
        min_samples_leaf: int = 10,
        max_features: Optional[Union[int, float, str]] = None,
        w_clf: float = 0.5,
        w_reg: float = 0.5,
        class_weight: Optional[str] = None,
        random_state: Optional[int] = 42,
        gini_scale: Optional[float] = None,
        mse_scale: Optional[float] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.w_clf = w_clf
        self.w_reg = w_reg
        self.class_weight = class_weight
        self.random_state = random_state
        self.gini_scale = gini_scale
        self.mse_scale = mse_scale

        self.root_: Optional[_Node] = None
        self.n_features_in_: int = 0
        self.gini_scale_: float = 1.0
        self.mse_scale_: float = 1.0
        self.feature_importances_: Optional[np.ndarray] = None
        self.n_leaves_: int = 0
        self.max_reached_depth_: int = 0
        self._class_w0: float = 1.0
        self._class_w1: float = 1.0

    def _compute_impurity(self, y_clf: np.ndarray, y_reg: np.ndarray, w_clf_arr: np.ndarray) -> Tuple[float, float]:
        w_sum = float(w_clf_arr.sum())
        p1 = float((y_clf * w_clf_arr).sum() / w_sum) if w_sum > 0 else 0.0
        gini = 2.0 * p1 * (1.0 - p1)
        mse = float(np.var(y_reg)) if len(y_reg) > 0 else 0.0
        return gini, mse

    def fit(self, X: np.ndarray, y_clf: np.ndarray, y_reg: np.ndarray) -> "MultiTaskDecisionTree":
        X = np.asarray(X, dtype=float)
        y_clf = np.asarray(y_clf, dtype=float)
        y_reg = np.asarray(y_reg, dtype=float)
        n_samples, n_features = X.shape
        self.n_features_in_ = n_features

        if self.class_weight == "balanced":
            n1 = float(y_clf.sum())
            n0 = float(n_samples - n1)
            self._class_w0 = n_samples / (2.0 * n0) if n0 > 0 else 1.0
            self._class_w1 = n_samples / (2.0 * n1) if n1 > 0 else 1.0
        elif self.class_weight is None:
            self._class_w0 = 1.0
            self._class_w1 = 1.0
        else:
            raise ValueError(f"Unsupported class_weight: {self.class_weight}")

        w_clf_arr = np.where(y_clf > 0.5, self._class_w1, self._class_w0)
        root_gini, root_mse = self._compute_impurity(y_clf, y_reg, w_clf_arr)
        self.gini_scale_ = float(self.gini_scale) if self.gini_scale is not None else max(root_gini, 1e-12)
        self.mse_scale_ = float(self.mse_scale) if self.mse_scale is not None else max(root_mse, 1e-12)

        self._rng = np.random.default_rng(self.random_state)
        self._k_features = _resolve_max_features(self.max_features, n_features)
        self._imp_gain = np.zeros(n_features, dtype=float)
        self._n_total = max(n_samples, 1)
        self.n_leaves_ = 0
        self.max_reached_depth_ = 0

        self.root_ = self._build(X, y_clf, y_reg, w_clf_arr, depth=0)
        total_imp = self._imp_gain.sum()
        self.feature_importances_ = (self._imp_gain / total_imp) if total_imp > 0 else self._imp_gain.copy()
        return self

    def _find_best_split(
        self,
        X: np.ndarray,
        y_clf: np.ndarray,
        y_reg: np.ndarray,
        w_clf_arr: np.ndarray,
        parent_gini: float,
        parent_mse: float,
    ) -> Tuple[Optional[int], Optional[float], float]:
        n = len(y_clf)
        min_leaf = self.min_samples_leaf
        if n < 2 * min_leaf:
            return None, None, 0.0

        if self._k_features < self.n_features_in_:
            feat_indices = self._rng.choice(self.n_features_in_, size=self._k_features, replace=False)
        else:
            feat_indices = np.arange(self.n_features_in_)

        best_gain = 0.0
        best_feat = None
        best_thr = None

        total_w = float(w_clf_arr.sum())
        total_wy = float((y_clf * w_clf_arr).sum())
        total_r = float(y_reg.sum())
        total_r2 = float((y_reg * y_reg).sum())

        inv_g = self.w_clf / self.gini_scale_
        inv_m = self.w_reg / self.mse_scale_

        for j in feat_indices:
            col = X[:, j]
            order = np.argsort(col, kind="mergesort")
            x_s = col[order]
            if x_s[0] == x_s[-1]:
                continue

            valid_mask = x_s[:-1] != x_s[1:]
            # Enforce min_samples_leaf on both sides
            valid_idx = np.flatnonzero(valid_mask)
            valid_idx = valid_idx[(valid_idx + 1 >= min_leaf) & (n - (valid_idx + 1) >= min_leaf)]
            if valid_idx.size == 0:
                continue

            y_c_s = y_clf[order]
            w_s = w_clf_arr[order]
            y_r_s = y_reg[order]

            cum_w = np.cumsum(w_s)[valid_idx]
            cum_wy = np.cumsum(y_c_s * w_s)[valid_idx]
            cum_r = np.cumsum(y_r_s)[valid_idx]
            cum_r2 = np.cumsum(y_r_s * y_r_s)[valid_idx]

            n_l = valid_idx + 1
            n_r = n - n_l

            rw_l = np.maximum(cum_w, 1e-12)
            rw_r = np.maximum(total_w - cum_w, 1e-12)
            p_l = cum_wy / rw_l
            p_r = (total_wy - cum_wy) / rw_r
            gini_l = 2.0 * p_l * (1.0 - p_l)
            gini_r = 2.0 * p_r * (1.0 - p_r)
            weighted_gini = (cum_w / total_w) * gini_l + ((total_w - cum_w) / total_w) * gini_r
            gain_gini = parent_gini - weighted_gini

            mean_l = cum_r / n_l
            mean_r = (total_r - cum_r) / n_r
            mse_l = np.maximum(cum_r2 / n_l - mean_l * mean_l, 0.0)
            mse_r = np.maximum((total_r2 - cum_r2) / n_r - mean_r * mean_r, 0.0)
            weighted_mse = (n_l / n) * mse_l + (n_r / n) * mse_r
            gain_mse = parent_mse - weighted_mse

            score = inv_g * gain_gini + inv_m * gain_mse
            local_best = int(np.argmax(score))
            local_score = float(score[local_best])
            if local_score > best_gain + 1e-12:
                k = int(valid_idx[local_best])
                best_gain = local_score
                best_feat = int(j)
                best_thr = float(0.5 * (x_s[k] + x_s[k + 1]))

        return best_feat, best_thr, best_gain

    def _build(
        self,
        X: np.ndarray,
        y_clf: np.ndarray,
        y_reg: np.ndarray,
        w_clf_arr: np.ndarray,
        depth: int,
    ) -> _Node:
        n = len(y_clf)
        gini, mse = self._compute_impurity(y_clf, y_reg, w_clf_arr)
        p_fail = float(np.mean(y_clf))
        pred_score = float(np.clip(np.mean(y_reg), 0.0, 100.0))
        self.max_reached_depth_ = max(self.max_reached_depth_, depth)

        stop_depth = (self.max_depth is not None) and (depth >= self.max_depth)
        stop_size = (n < self.min_samples_split) or (n < 2 * self.min_samples_leaf)
        stop_pure = (gini <= 1e-12) and (mse <= 1e-12)

        if stop_depth or stop_size or stop_pure:
            self.n_leaves_ += 1
            return _Node(True, n, p_fail, pred_score, gini, mse, depth)

        feat, thr, gain = self._find_best_split(X, y_clf, y_reg, w_clf_arr, gini, mse)
        if feat is None or thr is None:
            self.n_leaves_ += 1
            return _Node(True, n, p_fail, pred_score, gini, mse, depth)

        mask = X[:, feat] <= thr
        if mask.sum() < self.min_samples_leaf or (~mask).sum() < self.min_samples_leaf:
            self.n_leaves_ += 1
            return _Node(True, n, p_fail, pred_score, gini, mse, depth)

        self._imp_gain[feat] += (n / self._n_total) * gain
        left = self._build(X[mask], y_clf[mask], y_reg[mask], w_clf_arr[mask], depth + 1)
        right = self._build(X[~mask], y_clf[~mask], y_reg[~mask], w_clf_arr[~mask], depth + 1)
        return _Node(
            is_leaf=False,
            n_samples=n,
            p_fail=p_fail,
            pred_score=pred_score,
            gini=gini,
            mse=mse,
            depth=depth,
            feature_idx=feat,
            threshold=thr,
            gain=gain,
            left=left,
            right=right,
        )

    def _predict_one(self, row: np.ndarray) -> Tuple[float, float]:
        node = self.root_
        while node is not None and not node.is_leaf:
            if row[node.feature_idx] <= node.threshold:  # type: ignore[index]
                node = node.left
            else:
                node = node.right
        assert node is not None
        return node.p_fail, node.pred_score

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        n = len(X)
        p_fail = np.empty(n, dtype=float)
        pred_score = np.empty(n, dtype=float)
        for i in range(n):
            pf, sc = self._predict_one(X[i])
            p_fail[i] = pf
            pred_score[i] = sc
        return p_fail, pred_score

    def export_text(self, feature_names: Optional[Sequence[str]] = None, max_depth: Optional[int] = None) -> str:
        lines: List[str] = []

        def _walk(node: _Node, indent: str) -> None:
            if node.is_leaf or (max_depth is not None and node.depth >= max_depth):
                lines.append(
                    f"{indent}leaf: n={node.n_samples}, p_fail={node.p_fail:.3f}, pred_score={node.pred_score:.1f}"
                )
                return
            fname = feature_names[node.feature_idx] if feature_names is not None else f"f{node.feature_idx}"  # type: ignore[index]
            lines.append(
                f"{indent}{fname} <= {node.threshold:.2f} (n={node.n_samples}, gain={node.gain:.4f}, "
                f"p_fail={node.p_fail:.3f}, score={node.pred_score:.1f})"
            )
            _walk(node.left, indent + "  | ")  # type: ignore[arg-type]
            _walk(node.right, indent + "  | ")  # type: ignore[arg-type]

        if self.root_ is not None:
            _walk(self.root_, "")
        return "\n".join(lines)


class MultiTaskRandomForest:
    """Ensemble of MultiTaskDecisionTree trained with bootstrap and random feature subsets."""

    def __init__(
        self,
        n_estimators: int = 60,
        max_depth: Optional[int] = 4,
        min_samples_split: int = 2,
        min_samples_leaf: int = 10,
        max_features: Optional[Union[int, float, str]] = "sqrt",
        bootstrap: bool = True,
        max_samples: Optional[Union[int, float]] = None,
        w_clf: float = 0.5,
        w_reg: float = 0.5,
        class_weight: Optional[str] = None,
        random_state: Optional[int] = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.w_clf = w_clf
        self.w_reg = w_reg
        self.class_weight = class_weight
        self.random_state = random_state

        self.estimators_: List[MultiTaskDecisionTree] = []
        self.n_features_in_: int = 0
        self.gini_scale_: float = 1.0
        self.mse_scale_: float = 1.0
        self.feature_importances_: Optional[np.ndarray] = None
        self.oob_p_fail_: Optional[np.ndarray] = None
        self.oob_pred_score_: Optional[np.ndarray] = None
        self.oob_count_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y_clf: np.ndarray, y_reg: np.ndarray) -> "MultiTaskRandomForest":
        X = np.asarray(X, dtype=float)
        y_clf = np.asarray(y_clf, dtype=float)
        y_reg = np.asarray(y_reg, dtype=float)
        n_samples, n_features = X.shape
        self.n_features_in_ = n_features

        # Shared normalization scales computed on the full Train set only
        p1 = float(np.mean(y_clf))
        self.gini_scale_ = max(2.0 * p1 * (1.0 - p1), 1e-12)
        self.mse_scale_ = max(float(np.var(y_reg)), 1e-12)

        if self.max_samples is None:
            sample_size = n_samples
        elif isinstance(self.max_samples, float):
            sample_size = max(1, min(n_samples, int(np.ceil(self.max_samples * n_samples))))
        else:
            sample_size = max(1, min(n_samples, int(self.max_samples)))

        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        imp_sum = np.zeros(n_features, dtype=float)

        oob_p_sum = np.zeros(n_samples, dtype=float)
        oob_s_sum = np.zeros(n_samples, dtype=float)
        oob_cnt = np.zeros(n_samples, dtype=int)

        all_idx = np.arange(n_samples)
        for _ in range(self.n_estimators):
            tree_seed = int(rng.integers(0, 2**31 - 1))
            if self.bootstrap:
                draw = rng.integers(0, n_samples, size=sample_size)
                oob_mask = np.ones(n_samples, dtype=bool)
                oob_mask[draw] = False
                oob_idx = all_idx[oob_mask]
            else:
                draw = all_idx
                oob_idx = np.array([], dtype=int)

            tree = MultiTaskDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                w_clf=self.w_clf,
                w_reg=self.w_reg,
                class_weight=self.class_weight,
                random_state=tree_seed,
                gini_scale=self.gini_scale_,
                mse_scale=self.mse_scale_,
            )
            tree.fit(X[draw], y_clf[draw], y_reg[draw])
            self.estimators_.append(tree)
            if tree.feature_importances_ is not None:
                imp_sum += tree.feature_importances_

            if self.bootstrap and oob_idx.size > 0:
                pf_oob, sc_oob = tree.predict(X[oob_idx])
                oob_p_sum[oob_idx] += pf_oob
                oob_s_sum[oob_idx] += sc_oob
                oob_cnt[oob_idx] += 1

        self.feature_importances_ = imp_sum / max(len(self.estimators_), 1)
        if self.bootstrap:
            self.oob_count_ = oob_cnt
            self.oob_p_fail_ = np.where(oob_cnt > 0, oob_p_sum / np.maximum(oob_cnt, 1), np.nan)
            self.oob_pred_score_ = np.where(oob_cnt > 0, oob_s_sum / np.maximum(oob_cnt, 1), np.nan)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        n = len(X)
        p_sum = np.zeros(n, dtype=float)
        s_sum = np.zeros(n, dtype=float)
        for tree in self.estimators_:
            pf, sc = tree.predict(X)
            p_sum += pf
            s_sum += sc
        k = max(len(self.estimators_), 1)
        return p_sum / k, s_sum / k

    def get_params(self) -> Dict[str, Union[int, float, str, bool, None]]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "bootstrap": self.bootstrap,
            "max_samples": self.max_samples,
            "w_clf": self.w_clf,
            "w_reg": self.w_reg,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
            "criterion": "weighted_normalized_gini_mse",
        }


def run_sanity_check() -> str:
    """Deterministic unit check of MultiTaskDecisionTree and MultiTaskRandomForest on toy data."""
    rng = np.random.default_rng(7)
    n = 100
    x1 = rng.uniform(0, 100, size=n)
    x2 = rng.normal(10, 3, size=n)
    X_toy = np.column_stack([x1, x2])
    y_clf_toy = (x1 < 40).astype(int)
    y_reg_toy = np.clip(40.0 + 0.55 * x1 + rng.normal(0, 3.0, size=n), 0, 100)

    dt = MultiTaskDecisionTree(max_depth=3, min_samples_leaf=10, random_state=42).fit(X_toy, y_clf_toy, y_reg_toy)
    p_dt, s_dt = dt.predict(X_toy)
    assert np.all((p_dt >= 0) & (p_dt <= 1)), "DT p_fail out of [0, 1]"
    assert np.all((s_dt >= 0) & (s_dt <= 100)), "DT pred_score out of [0, 100]"
    dt_acc = float(np.mean((p_dt >= 0.5).astype(int) == y_clf_toy))
    dt_mae = float(np.mean(np.abs(s_dt - y_reg_toy)))

    rf = MultiTaskRandomForest(n_estimators=20, max_depth=3, min_samples_leaf=10, max_features="sqrt", random_state=42)
    rf.fit(X_toy, y_clf_toy, y_reg_toy)
    p_rf, s_rf = rf.predict(X_toy)
    assert np.all((p_rf >= 0) & (p_rf <= 1)), "RF p_fail out of [0, 1]"
    assert np.all((s_rf >= 0) & (s_rf <= 100)), "RF pred_score out of [0, 100]"
    rf_acc = float(np.mean((p_rf >= 0.5).astype(int) == y_clf_toy))
    rf_mae = float(np.mean(np.abs(s_rf - y_reg_toy)))

    valid_oob = rf.oob_count_ > 0
    oob_mae = float(np.mean(np.abs(rf.oob_pred_score_[valid_oob] - y_reg_toy[valid_oob])))

    # Pure node / tiny leaf guard check
    tiny_dt = MultiTaskDecisionTree(max_depth=4, min_samples_leaf=10, random_state=42)
    tiny_dt.fit(X_toy[:8], np.zeros(8), np.full(8, 75.0))
    assert tiny_dt.root_ is not None and tiny_dt.root_.is_leaf, "Tiny sample should stay a leaf"

    lines = [
        "=== SANITY CHECK: MultiTaskDecisionTree & MultiTaskRandomForest ===",
        f"Toy dataset: n={n}, features=2, positive_rate={y_clf_toy.mean():.2f}, score_range=[{y_reg_toy.min():.1f}, {y_reg_toy.max():.1f}]",
        f"DT gini_scale={dt.gini_scale_:.4f}, mse_scale={dt.mse_scale_:.4f}, leaves={dt.n_leaves_}, depth={dt.max_reached_depth_}",
        f"DT toy acc={dt_acc:.3f}, MAE={dt_mae:.2f}",
        f"RF toy acc={rf_acc:.3f}, MAE={rf_mae:.2f}, OOB_covered={int(valid_oob.sum())}/{n}, OOB_MAE={oob_mae:.2f}",
        "Tiny-sample leaf guard: PASSED",
        "Prediction bounds [0,1] and [0,100]: PASSED",
        "",
        "DT text structure:",
        dt.export_text(feature_names=["x1_clicks", "x2_days"], max_depth=3),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_sanity_check())
