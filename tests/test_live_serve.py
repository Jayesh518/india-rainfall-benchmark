import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

from indiarain.live.serve import _single_thread

x = np.random.default_rng(0).normal(size=(60, 3))
y = (x[:, 0] > 0).astype(int)


def test_single_thread_sets_n_jobs():
    rf = make_pipeline(RandomForestClassifier(n_estimators=5, n_jobs=-1)).fit(x, y)
    _single_thread(rf)
    assert rf[-1].n_jobs == 1


def test_single_thread_leaves_fitted_catboost_usable():
    catboost = pytest.importorskip("catboost")  # an optional model dependency
    cat = catboost.CatBoostClassifier(iterations=5, verbose=False, allow_writing_files=False, thread_count=2).fit(x, y)
    _single_thread(cat)
    assert cat.predict_proba(x[:1]).shape == (1, 2)
