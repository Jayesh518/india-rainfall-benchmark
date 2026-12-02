"""Replay service: skipped when the frozen results are not present on this machine."""

import pytest

from indiarain.serve import replay

pytestmark = pytest.mark.skipif(not (replay.RESULTS / "test_preds.parquet").exists(), reason="no frozen results")


def test_forecast_has_consistent_fields():
    st = replay.stations()[0]
    lo, _ = replay.date_range(st)
    f = replay.forecast(st, lo)
    assert 0 <= f["consensus"] <= 1 and f["disagreement"] >= 0
    assert f["conformal"]["set"]
    assert f["alert"]["threshold"] == pytest.approx(1 / 6)


def test_api_roundtrip_and_404():
    from fastapi.testclient import TestClient

    from api.main import app

    c = TestClient(app)
    st = replay.stations()[0]
    lo, _ = replay.date_range(st)
    assert c.get("/forecast", params={"station": st, "date": lo}).status_code == 200
    assert c.get("/forecast", params={"station": st, "date": "1999-01-01"}).status_code == 404
    assert c.get("/leaderboard").json()[0]["brier"] < 0.1
