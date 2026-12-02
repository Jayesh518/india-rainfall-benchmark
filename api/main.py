"""FastAPI service over the frozen test-year forecasts. Run: uvicorn api.main:app"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from indiarain.serve import replay

app = FastAPI(title="India next-day rain benchmark (replay)", version="0.1")


@app.get("/stations")
def stations() -> list[str]:
    return replay.stations()


@app.get("/leaderboard")
def leaderboard() -> list[dict]:
    return replay.leaderboard()


@app.get("/forecast")
def forecast(station: str, date: str, miss_cost: float = 5.0, alpha: float = 0.1) -> dict:
    try:
        return replay.forecast(station, date, miss_cost, alpha)
    except KeyError as err:
        lo, hi = replay.date_range(station) if station in replay.stations() else ("?", "?")
        raise HTTPException(404, f"no frozen forecast for {station} on {date}; test years {lo} to {hi}") from err
