"""
2026 FIFA World Cup — Static data
Elo ratings: eloratings.net, June 9 2026
Squad values: transfermarkt.us, June 9 2026 (€M)
"""

from __future__ import annotations
import math

GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cabo Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

ELO: dict[str, int] = {
    "Spain":                   2157,
    "Argentina":               2114,
    "France":                  2063,
    "England":                 2021,
    "Brazil":                  1991,
    "Portugal":                1986,
    "Colombia":                1982,
    "Netherlands":             1948,
    "Ecuador":                 1938,
    "Germany":                 1932,
    "Norway":                  1914,
    "Croatia":                 1911,
    "Turkey":                  1910,
    "Japan":                   1906,
    "Belgium":                 1893,
    "Uruguay":                 1892,
    "Switzerland":             1891,
    "Mexico":                  1875,
    "Senegal":                 1867,
    "Paraguay":                1833,
    "Austria":                 1830,
    "Morocco":                 1827,
    "Canada":                  1788,
    "Scotland":                1782,
    "Australia":               1777,
    "Iran":                    1772,
    "Algeria":                 1760,
    "South Korea":             1758,
    "Czechia":                 1740,
    "Panama":                  1730,
    "United States":           1726,
    "Uzbekistan":              1714,
    "Sweden":                  1712,
    "Egypt":                   1696,
    "Ivory Coast":             1695,
    "Jordan":                  1680,
    "DR Congo":                1652,
    "Tunisia":                 1628,
    "Iraq":                    1618,
    "Bosnia and Herzegovina":  1595,
    "Cabo Verde":              1578,
    "Saudi Arabia":            1569,
    "New Zealand":             1562,
    "Haiti":                   1548,
    "South Africa":            1518,
    "Ghana":                   1510,
    "Curaçao":                 1434,
    "Qatar":                   1421,
}

# Transfermarkt total squad market values (€M), June 9 2026
SQUAD_VALUES: dict[str, float] = {
    "France":                  1520.00,
    "England":                 1360.00,
    "Spain":                   1220.00,
    "Portugal":                1010.00,
    "Germany":                  947.00,
    "Brazil":                   928.20,
    "Argentina":                782.50,
    "Netherlands":              754.20,
    "Norway":                   589.90,
    "Belgium":                  547.50,
    "Ivory Coast":              522.10,
    "Morocco":                  498.30,
    "Senegal":                  478.10,
    "Turkey":                   473.70,
    "Sweden":                   406.08,
    "Croatia":                  387.30,
    "United States":            385.65,
    "Ecuador":                  368.70,
    "Uruguay":                  359.30,
    "Switzerland":              332.50,
    "Colombia":                 302.35,
    "Japan":                    270.85,
    "Algeria":                  256.90,
    "Austria":                  242.20,
    "Ghana":                    234.60,
    "Canada":                   198.65,
    "Mexico":                   191.85,
    "Czechia":                  188.18,
    "Scotland":                 170.25,
    "Paraguay":                 153.65,
    "Bosnia and Herzegovina":   151.60,
    "DR Congo":                 143.90,
    "South Korea":              139.05,
    "Egypt":                    116.48,
    "Uzbekistan":                85.33,
    "Australia":                 77.45,
    "Tunisia":                   69.95,
    "Haiti":                     55.90,
    "Cabo Verde":                54.50,
    "South Africa":              49.25,
    "Saudi Arabia":              40.68,
    "Panama":                    34.55,
    "New Zealand":               34.35,
    "Iran":                      32.05,
    "Curaçao":                   25.78,
    "Iraq":                      21.20,
    "Jordan":                    20.30,
    "Qatar":                     19.93,
}


def normalize_squad_values(
    elo_min: float = 1400.0,
    elo_max: float = 2160.0,
) -> dict[str, float]:
    """
    Map Transfermarkt squad values onto the Elo scale using log normalization.
    Market values are log-normally distributed so log scale gives better linearity.
    Qatar (€19.93M) → ~elo_min, France (€1,520M) → ~elo_max.
    """
    log_vals = {team: math.log(sv) for team, sv in SQUAD_VALUES.items()}
    lo = min(log_vals.values())
    hi = max(log_vals.values())
    span = hi - lo
    elo_span = elo_max - elo_min
    return {
        team: elo_min + (lv - lo) / span * elo_span
        for team, lv in log_vals.items()
    }


# Pre-computed once at import time — no runtime cost
_TM_NORMALIZED: dict[str, float] = normalize_squad_values()


def blend_ratings(alpha: float = 0.0) -> dict[str, float]:
    """
    Blend Elo and Transfermarkt ratings.
    alpha=0.0 → pure Elo (default, backward compatible)
    alpha=1.0 → pure Transfermarkt normalized to Elo scale
    alpha=0.3 → 70% Elo + 30% TM (recommended starting point)
    """
    if alpha == 0.0:
        return dict(ELO)
    return {
        team: (1.0 - alpha) * ELO[team] + alpha * _TM_NORMALIZED[team]
        for team in ELO
    }


# Reverse lookup: team → group
TEAM_GROUP: dict[str, str] = {
    team: group
    for group, teams in GROUPS.items()
    for team in teams
}

ALL_TEAMS = list(ELO.keys())
