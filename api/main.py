"""FastAPI service: frozen test-year forecasts, the Phase 16 live forecast, and the website.
Run: uvicorn api.main:app  then open http://127.0.0.1:8000"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from indiarain.config import ROOT
from indiarain.live import serve as live
from indiarain.serve import replay


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=live.warm_up, daemon=True).start()
    yield


app = FastAPI(title="India next-day rain benchmark (replay)", version="0.1", lifespan=lifespan)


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


@app.get("/api/cities")
def live_cities() -> list[str]:
    return live.cities()


@app.get("/api/live")
def live_forecast(city: str) -> dict:
    try:
        return live.forecast(city)
    except KeyError as err:
        raise HTTPException(404, f"unknown city: {city}") from err
    except live.LiveError as err:
        raise HTTPException(503, str(err)) from err


# last, so the routes above win over files of the same name
app.mount("/", StaticFiles(directory=ROOT / "site", html=True), name="site")
