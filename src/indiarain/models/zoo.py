"""Phase 5 model zoo (M1 classical ML, M2 boosting, a small neural net).

``make(name, params, seed)`` returns an estimator with ``fit(X, y)`` and ``predict_proba(X)``.
Linear and distance-based models standardise inside the pipeline; trees take raw values.
Station and zone codes are integer codes: trees use them directly, linear models drop them
(``NON_LINEAR_COLS``), CatBoost treats them as categorical.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NON_LINEAR_COLS = ("c_station", "c_zone", "c_month")
LINEAR_FAMILY = {
    "logistic_l2", "logistic_l1", "elasticnet", "lda", "qda", "gnb", "knn", "svm_linear",
    "svm_rbf", "mlp",
}


NATIVE_NAN = {"lightgbm", "xgboost", "catboost", "hist_gb"}


def make(name: str, params: dict[str, Any] | None = None, seed: int = 0):
    """Estimator for ``name``; models that cannot take NaN get a median imputer fitted per fit."""
    est = _make(name, params, seed)
    if name in NATIVE_NAN:
        return est
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    return make_pipeline(SimpleImputer(strategy="median"), est)


def _make(name: str, params: dict[str, Any] | None = None, seed: int = 0):
    p = dict(params or {})
    if name in ("logistic_l2", "logistic_l1", "elasticnet"):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if name == "logistic_l2":
            lr = LogisticRegression(C=p.get("C", 0.1), max_iter=400)
        elif name == "logistic_l1":
            lr = LogisticRegression(C=p.get("C", 0.05), penalty="l1", solver="saga", max_iter=120, tol=1e-3)
        else:
            lr = LogisticRegression(C=p.get("C", 0.05), penalty="elasticnet", l1_ratio=0.5,
                                    solver="saga", max_iter=120, tol=1e-3)
        return make_pipeline(StandardScaler(), lr)
    if name == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    if name == "qda":
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=p.get("reg", 0.6)))
    if name == "gnb":
        from sklearn.naive_bayes import GaussianNB
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), GaussianNB())
    if name == "knn":
        from sklearn.decomposition import PCA
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), PCA(20, random_state=seed),
                             KNeighborsClassifier(p.get("k", 150), n_jobs=8))
    if name == "svm_linear":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC

        return make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(LinearSVC(C=p.get("C", 0.01), dual=False), method="sigmoid", cv=3),
        )
    if name == "svm_rbf":  # RBF kernel through a Nystroem feature map (exact SVM is too slow at 150k rows)
        from sklearn.kernel_approximation import Nystroem
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            Nystroem(gamma=p.get("gamma", 0.004), n_components=600, random_state=seed),
            LogisticRegression(C=p.get("C", 1.0), max_iter=300),
        )
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            MLPClassifier((128, 64), alpha=p.get("alpha", 1e-3), early_stopping=True,
                          n_iter_no_change=6, max_iter=80, random_state=seed),
        )
    if name == "tree":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(max_depth=p.get("max_depth", 8), min_samples_leaf=200, random_state=seed)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=p.get("n_estimators", 300), min_samples_leaf=p.get("min_leaf", 30),
                                      max_features=p.get("max_features", 0.3), n_jobs=-1, random_state=seed)
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(n_estimators=p.get("n_estimators", 300), min_samples_leaf=p.get("min_leaf", 30),
                                    max_features=p.get("max_features", 0.4), n_jobs=-1, random_state=seed)
    if name == "adaboost":
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier

        return AdaBoostClassifier(DecisionTreeClassifier(max_depth=3, min_samples_leaf=100),
                                  n_estimators=150, learning_rate=0.1, random_state=seed)
    if name == "bagging":
        from sklearn.ensemble import BaggingClassifier
        from sklearn.tree import DecisionTreeClassifier

        return BaggingClassifier(DecisionTreeClassifier(max_depth=10, min_samples_leaf=50),
                                 n_estimators=100, max_samples=0.5, n_jobs=-1, random_state=seed)
    if name == "hist_gb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            learning_rate=p.get("learning_rate", 0.05), max_iter=p.get("max_iter", 300),
            max_leaf_nodes=p.get("max_leaf_nodes", 31), min_samples_leaf=p.get("min_samples_leaf", 100),
            l2_regularization=p.get("l2", 5.0), random_state=seed)
    if name == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=p.get("n_estimators", 400), learning_rate=p.get("learning_rate", 0.04),
            num_leaves=p.get("num_leaves", 31), min_child_samples=p.get("min_child_samples", 100),
            subsample=p.get("subsample", 0.8), subsample_freq=1,
            colsample_bytree=p.get("colsample_bytree", 0.5), reg_lambda=p.get("reg_lambda", 5.0),
            n_jobs=12, verbose=-1, random_state=seed)
    if name == "xgboost":
        import xgboost as xgb

        return xgb.XGBClassifier(
            n_estimators=p.get("n_estimators", 400), learning_rate=p.get("learning_rate", 0.04),
            max_depth=p.get("max_depth", 6), min_child_weight=p.get("min_child_weight", 20),
            subsample=p.get("subsample", 0.8), colsample_bytree=p.get("colsample_bytree", 0.5),
            reg_lambda=p.get("reg_lambda", 5.0), tree_method="hist", n_jobs=12, random_state=seed)
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=p.get("iterations", 600), learning_rate=p.get("learning_rate", 0.06),
            depth=p.get("depth", 6), l2_leaf_reg=p.get("l2_leaf_reg", 5.0),
            rsm=p.get("rsm", 0.5), random_seed=seed, verbose=0, thread_count=12)
    if name == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier

        return ExplainableBoostingClassifier(
            interactions=p.get("interactions", 0), max_rounds=p.get("max_rounds", 400),
            outer_bags=4, learning_rate=0.05, random_state=seed, n_jobs=8)
    raise KeyError(name)


def columns_for(name: str, cols: list[str]) -> list[str]:
    """Feature columns a model should see."""
    if name in LINEAR_FAMILY:
        return [c for c in cols if c not in NON_LINEAR_COLS]
    return cols


def to_numpy(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)
