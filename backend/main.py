"""
FastAPI server for the 2026 World Cup model.
"""

from __future__ import annotations
import sys
import os

# Ensure backend/ is on the path when run from any directory
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from simulation import run_simulation, group_match_predictions
from data import ELO, TEAM_GROUP

app = FastAPI(title="World Cup 2026 Model")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

# Serve frontend
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/api/simulate")
def simulate(
    n: int = Query(default=50_000, ge=1_000, le=200_000),
    home_advantage: int = Query(default=125, ge=0, le=300),
    sigma: int = Query(default=75, ge=0, le=200),
    tm_blend: float = Query(default=0.0, ge=0.0, le=1.0),
):
    """Run Monte Carlo simulation and return probabilities for all 48 teams."""
    return run_simulation(n_sims=n, home_advantage=home_advantage, sigma=sigma, tm_blend=tm_blend)


@app.get("/api/teams")
def teams():
    """Return all 48 teams with group and Elo rating."""
    return [
        {"team": team, "group": TEAM_GROUP[team], "elo": elo}
        for team, elo in sorted(ELO.items(), key=lambda x: x[1], reverse=True)
    ]


@app.get("/api/matches")
def matches(
    home_advantage: int = Query(default=125, ge=0, le=300),
    tm_blend: float = Query(default=0.0, ge=0.0, le=1.0),
):
    """
    Return W/D/L probabilities and expected goals for all 72 group-stage matches.
    Computed analytically — no Monte Carlo needed, returns instantly.
    """
    return group_match_predictions(home_advantage=home_advantage, tm_blend=tm_blend)
