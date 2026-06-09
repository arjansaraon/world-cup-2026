# 2026 World Cup Model — Project Context

## Goal

Build a local tool that:
1. Runs a Monte Carlo simulation of the 2026 FIFA World Cup using Elo-based team ratings blended with Transfermarkt squad values.
2. Compares model probabilities to publicly available sportsbook odds (wired in later).
3. Surfaces teams whose odds are at or below the model's consensus — potential value bets.
4. Allows personal filtering (eyeball list for now, structured criteria later).

The intended output is a simple web UI showing every team's advancement probability at each stage alongside any available odds-implied probability and the delta.

---

## Architecture

```
world-cup-2026/
├── backend/
│   ├── data.py          — Groups A-L, Elo ratings, Transfermarkt squad values, blend function
│   ├── simulation.py    — Monte Carlo engine + analytical match predictions
│   ├── main.py          — FastAPI server; /api/simulate, /api/teams, /api/matches
│   └── requirements.txt — fastapi, uvicorn
├── frontend/
│   └── index.html       — Single-file vanilla JS UI: 3 tabs, sortable table, group filter, controls
├── run.sh               — Creates venv, installs deps, starts uvicorn on :8000
└── CLAUDE.md            — This file
```

**Stack:** Python 3 + FastAPI backend, no-build vanilla JS frontend.

**To run:**
```bash
./run.sh          # http://localhost:8000
```

**API:**
```
GET /api/simulate?n=50000&home_advantage=125&sigma=75&tm_blend=0.3
GET /api/teams
GET /api/matches?home_advantage=125&tm_blend=0.3
```

---

## Frontend Tabs

1. **Tournament Odds** — sortable table of all 48 teams with advancement % at each stage (group → R16 → QF → SF → Final → Win). Requires simulation run.
2. **Expected Standings** — 12 group cards showing teams ranked by model group advancement %. Requires simulation run.
3. **Group Matches** — all 72 group-stage matches with W/D/L bars and xG, computed analytically (no simulation needed, loads on page load).

---

## Simulation Engine (simulation.py)

### Group Stage

- Full 6-game round-robin per group (72 matches total per simulation).
- Played in **3 explicit rounds** so game-context rho can be applied per round.
- Top 2 from each group advance automatically. Best 8 third-place teams (pts → GD → GF) also advance.

### Match Model

Goals drawn from Poisson(λ) with **Dixon-Coles low-score correction**:

```
λ_a = AVG_GOALS * 2 * E_a      where E_a = win_probability(elo_a, elo_b)
λ_b = AVG_GOALS * 2 * (1 - E_a)
```

**Game-context rho** (key design decision — user's idea):
| Round | Context | DC rho | Goals scale |
|-------|---------|--------|-------------|
| 1 | Cautious opener | 0.18 | 1.0 |
| 2 | Standard | 0.10 | 1.0 |
| 3 | Must-win, open play | 0.03 | 1.10 |

Higher rho → more 0-0 and 1-1 draws. Lower rho → more decisive results.

### Win Probability

Uses a **wider Elo divisor of 450** (vs standard chess 400) to compress per-match dominance, reducing overconfidence in heavily-favored teams across 7 knockout rounds.

### Path Variance

At the start of each simulation, each team's rating is sampled from `Normal(rating, σ)`:
- Default σ = 75 Elo points.
- Models injury, form, and tournament luck.
- Without this, Spain wins ~28% of sims; with σ=75 it compresses to ~23%.

### Host Advantage

USA, Canada, Mexico receive `+HOME_ADVANTAGE_ELO` (default 125) to their effective Elo **for group-stage matches only**. Knockout stages use base Elo (neutral venues).

### Knockout Bracket

**Actual 2026 FIFA bracket** is implemented (R32 matches 73-88, fixed):

```
M73  A2 vs B2           M74  E1 vs 3rd[0]
M75  F1 vs C2           M76  C1 vs F2
M77  I1 vs 3rd[1]       M78  E2 vs I2
M79  A1 vs 3rd[2]       M80  L1 vs 3rd[3]
M81  D1 vs 3rd[4]       M82  G1 vs 3rd[5]
M83  K2 vs L2           M84  H1 vs J2
M85  B1 vs 3rd[6]       M86  J1 vs H2
M87  K1 vs 3rd[7]       M88  D2 vs G2
```

**Third-place assignment:** Randomized (not full 495-scenario lookup) with one constraint: a 3rd-place team cannot face the winner of their own group. Uses shuffle + retry, backtracking fallback.

**R16 → QF → SF → Final:**
```
R16: M89=W(73)vsW(74), M90=W(75)vsW(76), ..., M96=W(87)vsW(88)
QF:  M97=W(M89)vsW(M90), M99=W(M91)vsW(M92), M98=W(M93)vsW(M94), M100=W(M95)vsW(M96)
SF:  M101=W(M97)vsW(M99), M102=W(M98)vsW(M100)
Final: W(M101) vs W(M102)
```

Knockout draws → extra time / penalties: 50/50 biased toward higher Elo team (dampened 30%).

---

## Data Sources

| Data | Source | Notes |
|------|--------|-------|
| Elo ratings | eloratings.net (JS-rendered, extracted manually) | As of June 9, 2026 |
| Transfermarkt squad values | transfermarkt.us (scraped June 9, 2026) | €M total squad value, all 48 teams |
| Groups A-L | FIFA official draw + user screenshot | Confirmed all 48 teams |
| Sportsbook odds | Not yet wired in | Plan: The Odds API free tier |
| Reference group advancement | The Athletic model | Used for manual comparison; biggest gaps: Ghana (−37pp), Panama (+35pp), Iran (+25pp), Ecuador (+23pp) |

---

## Key Decisions Made

1. **Elo + Transfermarkt blend** — `blend_ratings(alpha)` in data.py. Default alpha=0.3 (70% Elo, 30% TM log-normalized). Pure Elo overestimates Spain/Argentina (long-run Elo peak); TM blend corrects toward current squad reality. African/Balkan teams (Ghana, Ivory Coast, DR Congo, Bosnia) are most underrated by pure Elo.

2. **Dixon-Coles rho is game-context-aware** — user's insight that game 1 is more cautious and game 3 is more open/attacking. Standard implementations use a fixed rho.

3. **3rd-place slot assignment is randomized** (not the full 495-scenario FIFA table). Valid enough for a Monte Carlo averaged over 50k sims.

4. **Host advantage is group-stage only** — USA/Canada/Mexico get +125 Elo in group play, base Elo in knockouts (neutral sites).

5. **Bracket is fixed** — actual 2026 R32 structure is hardcoded, not randomized by halves. This fixes England's winner% (which was underestimated by ~4% when bracket was random).

6. **Sigma = 75** is the default noise level. At 30% TM blend + σ=75, Spain wins ~20% vs Opta's ~16%; remaining gap is Opta using xG-based squad ratings.

7. **Analytical match predictions** — `group_match_predictions()` computes W/D/L probabilities via Poisson joint distribution (no Monte Carlo), returns instantly. Exposed via `/api/matches`.

---

## Known Gaps / Next Steps

- [ ] Wire in sportsbook odds (The Odds API) → add implied probability column + value delta
- [ ] Personal filter column (once criteria are defined)
- [ ] Full 495-scenario third-place lookup (low priority — current approach is accurate enough at 50k sims)
- [ ] Live results ingestion once group stage begins (update advancement probabilities in real time)
