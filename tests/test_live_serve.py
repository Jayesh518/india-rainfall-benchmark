import numpy as np
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

from indiarain.live.serve import _single_thread


def test_single_thread_handles_fitted_models():
    x = np.random.default_rng(0).normal(size=(60, 3))
    y = (x[:, 0] > 0).astype(int)
    rf = make_pipeline(RandomForestClassifier(n_estimators=5, n_jobs=-1)).fit(x, y)
    cat = CatBoostClassifier(iterations=5, verbose=False, allow_writing_files=False, thread_count=2).fit(x, y)
    for model in (rf, cat):
        _single_thread(model)
        assert model.predict_proba(x[:1]).shape == (1, 2)
    assert rf[-1].n_jobs == 1
