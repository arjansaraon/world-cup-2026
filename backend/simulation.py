"""
Monte Carlo simulation engine for the 2026 FIFA World Cup.

Group stage
-----------
Full 6-game round-robin per group. Top 2 advance automatically; best 8
third-place teams (by pts → GD → GF) fill the remaining R32 slots.

Knockout bracket (actual 2026 structure)
-----------------------------------------
R32 (matches 73-88) → R16 (89-96) → QF (97-100) → SF (101-102) → Final (103)

  M73  A2 vs B2           M74  E1 vs 3rd[0]
  M75  F1 vs C2           M76  C1 vs F2
  M77  I1 vs 3rd[1]       M78  E2 vs I2
  M79  A1 vs 3rd[2]       M80  L1 vs 3rd[3]
  M81  D1 vs 3rd[4]       M82  G1 vs 3rd[5]
  M83  K2 vs L2           M84  H1 vs J2
  M85  B1 vs 3rd[6]       M86  J1 vs H2
  M87  K1 vs 3rd[7]       M88  D2 vs G2

  R16 M89 = W(73) vs W(74)    R16 M90 = W(75) vs W(76)   → QF M97
  R16 M91 = W(77) vs W(78)    R16 M92 = W(79) vs W(80)   → QF M99
  R16 M93 = W(81) vs W(82)    R16 M94 = W(83) vs W(84)   → QF M98
  R16 M95 = W(85) vs W(86)    R16 M96 = W(87) vs W(88)   → QF M100

  SF M101 = W(M97) vs W(M99)
  SF M102 = W(M98) vs W(M100)
  Final M103 = W(M101) vs W(M102)

Third-place assignment
----------------------
The 8 best third-place teams are assigned randomly to the 8 slots with one
constraint: a team cannot face the winner of their own group in R32.
Slots have forbidden groups = the group whose winner they would face:
  slot 0 → E, slot 1 → I, slot 2 → A, slot 3 → L,
  slot 4 → D, slot 5 → G, slot 6 → B, slot 7 → K

Extensibility
-------------
- Replace / wrap expected_lambdas() to plug in any rating model.
- Adjust HOME_ADVANTAGE_ELO, RATING_NOISE_SIGMA, ELO_DIVISOR to tune output.
"""

from __future__ import annotations
import math
import random
from random import gauss
from collections import defaultdict
from typing import Any

from data import GROUPS, ELO, TEAM_GROUP, blend_ratings

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

AVG_GOALS_PER_TEAM = 1.15   # calibrated to international football

# Host nations receive this Elo bonus in group-stage matches only.
HOST_TEAMS: set[str] = {"United States", "Canada", "Mexico"}
HOME_ADVANTAGE_ELO: int = 125

# Per-sim Elo jitter — models injury/form uncertainty, spreads winner%.
RATING_NOISE_SIGMA: int = 75

# Wider divisor compresses per-match dominance (standard chess=400, football≈500-600).
ELO_DIVISOR: int = 450

# Dixon-Coles rho by group-stage game number.
# Game 1: teams play cautiously → more 0-0 / 1-1 draws (high rho).
# Game 2: standard play.
# Game 3: must-win pressure, open play → fewer low-score draws (low rho),
#          and slightly inflated goal rate to reflect attacking intent.
DC_RHO_BY_GAME: list[float] = [0.18, 0.10, 0.03]
GOALS_SCALE_GAME3: float    = 1.10   # 10% more goals in decisive group game


# ---------------------------------------------------------------------------
# Match simulation
# ---------------------------------------------------------------------------

def win_probability(elo_a: int, elo_b: int) -> float:
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / ELO_DIVISOR))


def expected_lambdas(elo_a: int, elo_b: int) -> tuple[float, float]:
    e_a = win_probability(elo_a, elo_b)
    lam_a = AVG_GOALS_PER_TEAM * 2.0 * e_a
    lam_b = AVG_GOALS_PER_TEAM * 2.0 * (1.0 - e_a)
    return max(0.3, min(4.0, lam_a)), max(0.3, min(4.0, lam_b))


def _poisson_sample(lam: float) -> int:
    L = math.exp(-lam)
    k, p = 0, 1.0
    while p > L:
        k += 1
        p *= random.random()
    return k - 1


def _dixon_coles_weight(ga: int, gb: int, lam_a: float, lam_b: float, rho: float) -> float:
    """
    Dixon-Coles correction for low-scoring outcomes.
    rho > 0: upweights 0-0 / 1-1 draws (cautious play).
    rho < 0: downweights them (open, must-win play).
    """
    if ga == 0 and gb == 0:
        return max(0.01, 1.0 - lam_a * lam_b * rho)
    if ga == 1 and gb == 0:
        return max(0.01, 1.0 + lam_b * rho)
    if ga == 0 and gb == 1:
        return max(0.01, 1.0 + lam_a * rho)
    if ga == 1 and gb == 1:
        return max(0.01, 1.0 - rho)
    return 1.0


def simulate_match(elo_a: int, elo_b: int, rho: float = 0.10,
                   goals_scale: float = 1.0) -> tuple[int, int]:
    """
    Sample a scoreline with Dixon-Coles correction.
    rho    — controls draw bias (higher = more 0-0/1-1, lower = more decisive).
    goals_scale — multiplies expected goals (>1 for aggressive game 3 play).
    """
    lam_a, lam_b = expected_lambdas(elo_a, elo_b)
    lam_a *= goals_scale
    lam_b *= goals_scale
    for _ in range(50):
        ga = _poisson_sample(lam_a)
        gb = _poisson_sample(lam_b)
        w = _dixon_coles_weight(ga, gb, lam_a, lam_b, rho)
        if random.random() < w:
            return ga, gb
    return _poisson_sample(lam_a), _poisson_sample(lam_b)


def simulate_knockout_match(elo_a: int, elo_b: int) -> int:
    """0 if A wins, 1 if B wins. Draws resolved via biased coin (ET/penalties)."""
    ga, gb = simulate_match(elo_a, elo_b)
    if ga != gb:
        return 0 if ga > gb else 1
    e_a = win_probability(elo_a, elo_b)
    p_a = 0.5 + (e_a - 0.5) * 0.3   # dampened advantage in shoot-out
    return 0 if random.random() < p_a else 1


# ---------------------------------------------------------------------------
# Group stage
# ---------------------------------------------------------------------------

def _sort_key(stats: dict) -> tuple:
    return (stats["pts"], stats["gd"], stats["gf"], random.random())


def simulate_group(teams: list[str], elo: dict[str, int]) -> list[dict]:
    """
    Full round-robin for a 4-team group, played in 3 explicit rounds.
    Each round gets a different Dixon-Coles rho and goals scale:
      Round 1 (game 1 for all) — cautious, high draw rate.
      Round 2 (game 2 for all) — standard.
      Round 3 (game 3 for all) — aggressive, open, fewer draws.
    Returns standings sorted 1st→4th.
    """
    # 3 rounds of 2 matches each (standard round-robin for 4 teams)
    rounds: list[list[tuple[int,int]]] = [
        [(0,1), (2,3)],
        [(0,2), (1,3)],
        [(0,3), (1,2)],
    ]
    stats: dict[str, dict] = {
        t: {"team": t, "pts": 0, "gf": 0, "ga": 0, "gd": 0}
        for t in teams
    }
    for round_idx, pairs in enumerate(rounds):
        rho   = DC_RHO_BY_GAME[round_idx]
        scale = GOALS_SCALE_GAME3 if round_idx == 2 else 1.0
        for i, j in pairs:
            a, b = teams[i], teams[j]
            ga, gb = simulate_match(elo[a], elo[b], rho=rho, goals_scale=scale)
            stats[a]["gf"] += ga; stats[a]["ga"] += gb
            stats[b]["gf"] += gb; stats[b]["ga"] += ga
            if ga > gb:
                stats[a]["pts"] += 3
            elif gb > ga:
                stats[b]["pts"] += 3
            else:
                stats[a]["pts"] += 1; stats[b]["pts"] += 1

    for s in stats.values():
        s["gd"] = s["gf"] - s["ga"]

    return sorted(stats.values(), key=_sort_key, reverse=True)


def simulate_all_groups(elo: dict[str, int]) -> dict[str, list[dict]]:
    return {g: simulate_group(teams, elo) for g, teams in GROUPS.items()}


# Group-stage round structure: (team_index_a, team_index_b) for each of 3 rounds
GROUP_ROUNDS: list[list[tuple[int,int]]] = [
    [(0,1), (2,3)],
    [(0,2), (1,3)],
    [(0,3), (1,2)],
]


def _poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def match_probabilities(
    elo_a: int, elo_b: int,
    rho: float = 0.10,
    goals_scale: float = 1.0,
    max_goals: int = 8,
) -> dict[str, float]:
    """
    Analytically compute P(A wins), P(Draw), P(B wins), and E[goals] for A and B.
    Uses Poisson joint distribution with Dixon-Coles low-score correction.
    """
    lam_a, lam_b = expected_lambdas(elo_a, elo_b)
    lam_a *= goals_scale
    lam_b *= goals_scale

    p_win = p_draw = p_loss = 0.0
    total_weight = 0.0

    for ga in range(max_goals + 1):
        for gb in range(max_goals + 1):
            p = _poisson_pmf(ga, lam_a) * _poisson_pmf(gb, lam_b)
            w = _dixon_coles_weight(ga, gb, lam_a, lam_b, rho)
            wp = p * w
            total_weight += wp
            if ga > gb:
                p_win += wp
            elif ga == gb:
                p_draw += wp
            else:
                p_loss += wp

    p_win  /= total_weight
    p_draw /= total_weight
    p_loss /= total_weight

    return {
        "p_win":  round(p_win,  4),
        "p_draw": round(p_draw, 4),
        "p_loss": round(p_loss, 4),
        "xg_a":   round(lam_a,  2),
        "xg_b":   round(lam_b,  2),
    }


def group_match_predictions(
    home_advantage: int = HOME_ADVANTAGE_ELO,
    tm_blend: float = 0.0,
) -> dict:
    """
    Return W/D/L odds and expected goals for every group-stage match,
    broken down by group and round.
    """
    base_ratings = blend_ratings(tm_blend)
    out: dict[str, dict] = {}
    for group, teams in GROUPS.items():
        matches = []
        for round_idx, pairs in enumerate(GROUP_ROUNDS):
            rho   = DC_RHO_BY_GAME[round_idx]
            scale = GOALS_SCALE_GAME3 if round_idx == 2 else 1.0
            for i, j in pairs:
                ta, tb = teams[i], teams[j]
                elo_a = int(base_ratings[ta]) + (home_advantage if ta in HOST_TEAMS else 0)
                elo_b = int(base_ratings[tb]) + (home_advantage if tb in HOST_TEAMS else 0)
                probs = match_probabilities(elo_a, elo_b, rho=rho, goals_scale=scale)
                matches.append({
                    "round":    round_idx + 1,
                    "team_a":   ta,
                    "team_b":   tb,
                    "elo_a":    elo_a,
                    "elo_b":    elo_b,
                    **probs,
                })
        out[group] = {
            "teams": teams,
            "matches": sorted(matches, key=lambda m: m["round"]),
        }
    return out


def select_qualifiers(
    standings: dict[str, list[dict]]
) -> tuple[dict[str, str], dict[str, str], list[tuple[str, str]]]:
    """
    Returns:
      firsts  – {group: team}
      seconds – {group: team}
      thirds  – list of (team, group) for best-8 third-place teams
    """
    firsts: dict[str, str] = {}
    seconds: dict[str, str] = {}
    all_thirds: list[dict] = []

    for group, rows in standings.items():
        firsts[group] = rows[0]["team"]
        seconds[group] = rows[1]["team"]
        all_thirds.append(rows[2])

    best8 = sorted(all_thirds, key=_sort_key, reverse=True)[:8]
    thirds = [(r["team"], TEAM_GROUP[r["team"]]) for r in best8]
    return firsts, seconds, thirds


# ---------------------------------------------------------------------------
# Third-place slot assignment
# ---------------------------------------------------------------------------

# Slot index → group of the OPPONENT (winner) they'd face in R32.
# A team from group X cannot be assigned to the slot where forbidden = X.
THIRD_SLOT_FORBIDDEN: list[str] = ["E", "I", "A", "L", "D", "G", "B", "K"]


def _assign_thirds(thirds: list[tuple[str, str]]) -> list[str]:
    """
    Randomly assign 8 third-place (team, group) pairs to 8 slots.
    Constraint: THIRD_SLOT_FORBIDDEN[i] != team's group.
    Uses shuffle + retry; falls back to backtracking.
    """
    teams  = [t for t, _ in thirds]
    groups = [g for _, g in thirds]
    idx    = list(range(8))

    for _ in range(300):
        random.shuffle(idx)
        if all(groups[idx[i]] != THIRD_SLOT_FORBIDDEN[i] for i in range(8)):
            return [teams[idx[i]] for i in range(8)]

    # Backtracking fallback (rare edge case)
    result: list[str] = [""] * 8
    used = [False] * 8

    def bt(slot: int) -> bool:
        if slot == 8:
            return True
        for i in range(8):
            if used[i]:
                continue
            if groups[i] == THIRD_SLOT_FORBIDDEN[slot]:
                continue
            result[slot] = teams[i]
            used[i] = True
            if bt(slot + 1):
                return True
            used[i] = False
        return False

    bt(0)
    return result


# ---------------------------------------------------------------------------
# Knockout bracket (actual 2026 structure)
# ---------------------------------------------------------------------------

# R32: 16 matches, each defined as (spec_a, spec_b)
# spec: ('1', group) = winner, ('2', group) = runner-up, ('3', slot_idx) = 3rd
R32_STRUCTURE: list[tuple] = [
    (("2","A"), ("2","B")),   # M73
    (("1","E"), ("3", 0)),    # M74
    (("1","F"), ("2","C")),   # M75
    (("1","C"), ("2","F")),   # M76
    (("1","I"), ("3", 1)),    # M77
    (("2","E"), ("2","I")),   # M78
    (("1","A"), ("3", 2)),    # M79
    (("1","L"), ("3", 3)),    # M80
    (("1","D"), ("3", 4)),    # M81
    (("1","G"), ("3", 5)),    # M82
    (("2","K"), ("2","L")),   # M83
    (("1","H"), ("2","J")),   # M84
    (("1","B"), ("3", 6)),    # M85
    (("1","J"), ("2","H")),   # M86
    (("1","K"), ("3", 7)),    # M87
    (("2","D"), ("2","G")),   # M88
]

# R16 pairs: which two R32 match indices → each R16 match (M89-M96)
# M89=W(73)vsW(74), M90=W(75)vsW(76), M91=W(77)vsW(78), M92=W(79)vsW(80),
# M93=W(81)vsW(82), M94=W(83)vsW(84), M95=W(85)vsW(86), M96=W(87)vsW(88)
R16_PAIRS: list[tuple[int,int]] = [
    (0, 1), (2, 3), (4, 5), (6, 7),
    (8, 9), (10,11), (12,13), (14,15),
]

# QF pairs into R16 results list (0-7):
# M97=W(M89)vsW(M90) → R16[0] vs R16[1]
# M99=W(M91)vsW(M92) → R16[2] vs R16[3]
# M98=W(M93)vsW(M94) → R16[4] vs R16[5]
# M100=W(M95)vsW(M96) → R16[6] vs R16[7]
QF_PAIRS: list[tuple[int,int]] = [(0,1), (2,3), (4,5), (6,7)]

# SF pairs into QF results list (0-3):
# SF M101 = W(M97) vs W(M99)  → QF[0] vs QF[1]
# SF M102 = W(M98) vs W(M100) → QF[2] vs QF[3]
SF_PAIRS: list[tuple[int,int]] = [(0,1), (2,3)]


def _resolve(spec: tuple, firsts: dict, seconds: dict, slot_teams: list[str]) -> str:
    kind, val = spec
    if kind == "1":
        return firsts[val]
    if kind == "2":
        return seconds[val]
    return slot_teams[val]   # kind == "3"


def _play_round(matchups: list[tuple[str,str]], elo: dict[str,int]) -> list[str]:
    return [
        a if simulate_knockout_match(elo[a], elo[b]) == 0 else b
        for a, b in matchups
    ]


def simulate_knockout(
    firsts: dict[str, str],
    seconds: dict[str, str],
    thirds: list[tuple[str, str]],
    elo: dict[str, int],
    stage_tracker: dict[str, list[str]],
) -> str:
    # Assign third-place teams to their 8 slots
    slot_teams = _assign_thirds(thirds)

    # --- R32 ---
    r32_pairs = [
        (_resolve(s1, firsts, seconds, slot_teams),
         _resolve(s2, firsts, seconds, slot_teams))
        for s1, s2 in R32_STRUCTURE
    ]
    r32_winners = _play_round(r32_pairs, elo)
    stage_tracker["r16"].extend(r32_winners)  # won R32 → plays in R16

    # --- R16 ---
    r16_pairs = [(r32_winners[a], r32_winners[b]) for a, b in R16_PAIRS]
    r16_winners = _play_round(r16_pairs, elo)
    stage_tracker["qf"].extend(r16_winners)

    # --- QF ---
    qf_pairs = [(r16_winners[a], r16_winners[b]) for a, b in QF_PAIRS]
    qf_winners = _play_round(qf_pairs, elo)
    stage_tracker["sf"].extend(qf_winners)

    # --- SF ---
    sf_pairs = [(qf_winners[a], qf_winners[b]) for a, b in SF_PAIRS]
    sf_winners = _play_round(sf_pairs, elo)
    stage_tracker["final"].extend(sf_winners)

    # --- Final ---
    a, b = sf_winners
    champion = a if simulate_knockout_match(elo[a], elo[b]) == 0 else b
    stage_tracker["winner"].append(champion)
    return champion


# ---------------------------------------------------------------------------
# Full Monte Carlo runner
# ---------------------------------------------------------------------------

STAGES = ["group", "r16", "qf", "sf", "final", "winner"]


def run_simulation(
    n_sims: int = 50_000,
    home_advantage: int = HOME_ADVANTAGE_ELO,
    sigma: int = RATING_NOISE_SIGMA,
    tm_blend: float = 0.0,
) -> dict[str, Any]:
    base_ratings = blend_ratings(tm_blend)   # dict[str, float]; pure Elo if tm_blend=0
    counts: dict[str, dict[str, int]] = {s: defaultdict(int) for s in STAGES}

    for _ in range(n_sims):
        # Per-sim noise around blended base ratings
        noisy_elo = {
            team: max(800, int(gauss(rating, sigma)))
            for team, rating in base_ratings.items()
        }

        # Group stage: noisy Elo + host bonus
        group_elo = {
            team: (r + home_advantage if team in HOST_TEAMS else r)
            for team, r in noisy_elo.items()
        }

        standings = simulate_all_groups(group_elo)
        firsts, seconds, thirds = select_qualifiers(standings)

        for team in list(firsts.values()) + list(seconds.values()) + [t for t, _ in thirds]:
            counts["group"][team] += 1

        stage_tracker: dict[str, list[str]] = {s: [] for s in STAGES[1:]}
        simulate_knockout(firsts, seconds, thirds, noisy_elo, stage_tracker)

        for stage in STAGES[1:]:
            for team in stage_tracker[stage]:
                counts[stage][team] += 1

    results = []
    for team in sorted(ELO.keys()):
        probs = {s: round(counts[s][team] / n_sims, 4) for s in STAGES}
        blended = base_ratings[team]
        effective = int(blended + home_advantage) if team in HOST_TEAMS else int(blended)
        results.append({
            "team": team,
            "group": TEAM_GROUP[team],
            "elo": ELO[team],
            "elo_effective": effective,
            "probs": probs,
        })

    results.sort(key=lambda r: r["probs"]["winner"], reverse=True)
    return {
        "n_sims": n_sims,
        "home_advantage": home_advantage,
        "sigma": sigma,
        "tm_blend": tm_blend,
        "host_teams": list(HOST_TEAMS),
        "teams": results,
    }
