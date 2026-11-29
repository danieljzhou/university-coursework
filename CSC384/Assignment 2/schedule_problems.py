"""
NFL Schedule problem definitions and helper functions.
Do not modify this file.
"""
from itertools import combinations


TEAM_COLORS = {
    "Eagles": "#004C54", "Cowboys": "#003594", "Giants": "#0B2265",
    "Commanders": "#5A1414", "49ers": "#AA0000", "Bears": "#0B162A",
    "Packers": "#203731", "Lions": "#0076B6",
}

TEAM_ABBREV = {
    "Eagles": "PHI", "Cowboys": "DAL", "Giants": "NYG",
    "Commanders": "WAS", "49ers": "SF", "Bears": "CHI",
    "Packers": "GB", "Lions": "DET",
}

PROBLEMS = [
    # 0: 4 teams, 1 division, 8 weeks (easy)
    {
        "name": "NFC East (4 teams)",
        "teams": ["Eagles", "Cowboys", "Giants", "Commanders"],
        "divisions": [["Eagles", "Cowboys", "Giants", "Commanders"]],
        "weeks": 8,
        "fixed": [("Eagles", "Cowboys", 8)],
        "ordering": [],
    },
    # 1: 4 teams, 1 division, 8 weeks + ordering
    {
        "name": "NFC East + ordering",
        "teams": ["Eagles", "Cowboys", "Giants", "Commanders"],
        "divisions": [["Eagles", "Cowboys", "Giants", "Commanders"]],
        "weeks": 8,
        "fixed": [("Eagles", "Cowboys", 8)],
        "ordering": [("Eagles", "Giants", "<", "Eagles", "Cowboys")],
    },
    # 2: 4 teams, 1 division, 5 weeks (unsolvable — not enough weeks)
    {
        "name": "NFC East impossible",
        "teams": ["Eagles", "Cowboys", "Giants", "Commanders"],
        "divisions": [["Eagles", "Cowboys", "Giants", "Commanders"]],
        "weeks": 5,
        "fixed": [],
        "ordering": [],
    },
    # 3: 8 teams, 2 divisions, 12 weeks (medium)
    {
        "name": "8-team 2-division",
        "teams": ["Eagles", "Cowboys", "Giants", "Commanders",
                  "49ers", "Bears", "Packers", "Lions"],
        "divisions": [["Eagles", "Cowboys", "Giants", "Commanders"],
                      ["49ers", "Bears", "Packers", "Lions"]],
        "weeks": 12,
        "fixed": [("Eagles", "Cowboys", 12)],
        "ordering": [("Eagles", "49ers", "<", "Eagles", "Cowboys")],
    },
    # 4: 8 teams, 2 divisions, 12 weeks + more ordering (hard)
    {
        "name": "8-team + ordering",
        "teams": ["Eagles", "Cowboys", "Giants", "Commanders",
                  "49ers", "Bears", "Packers", "Lions"],
        "divisions": [["Eagles", "Cowboys", "Giants", "Commanders"],
                      ["49ers", "Bears", "Packers", "Lions"]],
        "weeks": 12,
        "fixed": [("Eagles", "Cowboys", 12), ("Packers", "Bears", 12)],
        "ordering": [("Eagles", "49ers", "<", "Eagles", "Cowboys"),
                     ("Packers", "Lions", "<", "Packers", "Bears")],
    },
    # 5: 8 teams, 2 divisions, 13 weeks (medium — more slack)
    {
        "name": "8-team 13 weeks",
        "teams": ["Eagles", "Cowboys", "Giants", "Commanders",
                  "49ers", "Bears", "Packers", "Lions"],
        "divisions": [["Eagles", "Cowboys", "Giants", "Commanders"],
                      ["49ers", "Bears", "Packers", "Lions"]],
        "weeks": 13,
        "fixed": [("Eagles", "Cowboys", 13)],
        "ordering": [("Eagles", "49ers", "<", "Eagles", "Cowboys")],
    },
    {
        "name": "NFC East tight (GAC)",
        "teams": ["Eagles", "Cowboys", "Giants", "Commanders"],
        "divisions": [["Eagles", "Cowboys", "Giants", "Commanders"]],
        "weeks": 7,
        "fixed": [("Eagles", "Cowboys", 7), ("Giants", "Commanders", 1)],
        "ordering": [("Eagles", "Giants", "<", "Eagles", "Cowboys"),
                     ("Cowboys", "Giants", "<", "Cowboys", "Commanders")],
    },
    {
        "name": "8-team constrained",
        "teams": ["Eagles", "Cowboys", "Giants", "Commanders",
                  "49ers", "Bears", "Packers", "Lions"],
        "divisions": [["Eagles", "Cowboys", "Giants", "Commanders"],
                      ["49ers", "Bears", "Packers", "Lions"]],
        "weeks": 11,
        "fixed": [("Cowboys", "Eagles", 1), ("Commanders", "Giants", 11),
                  ("49ers", "Bears", 1), ("Packers", "Lions", 11)],
        "ordering": [("Cowboys", "Eagles", "<", "Eagles", "Giants"),
                     ("Eagles", "Giants", "<", "Commanders", "Eagles"),
                     ("Commanders", "Eagles", "<", "Commanders", "Giants"),
                     ("49ers", "Bears", "<", "Bears", "Packers"),
                     ("Bears", "Packers", "<", "Lions", "Bears"),
                     ("Lions", "Bears", "<", "Lions", "Packers"),
                     ("Eagles", "49ers", "<", "Eagles", "Giants"),
                     ("Cowboys", "Bears", "<", "Cowboys", "Giants")],
    },
]


def make_game_key(team1: str, team2: str) -> tuple[str, str]:
    """Return a canonical (sorted) tuple for a game between two teams."""
    return (min(team1, team2), max(team1, team2))


def generate_games(divisions: list[list[str]]) -> list[tuple[str, str, int]]:
    """
    Generate all games: double round-robin within division, single across.
    Returns list of (team1, team2, meeting_number) tuples.
    """
    all_games = []
    for div in divisions:
        for t1, t2 in combinations(div, 2):
            gk = make_game_key(t1, t2)
            all_games.append((gk[0], gk[1], 1))
            all_games.append((gk[0], gk[1], 2))
    for i, d1 in enumerate(divisions):
        for d2 in divisions[i+1:]:
            for t1 in d1:
                for t2 in d2:
                    gk = make_game_key(t1, t2)
                    all_games.append((gk[0], gk[1], 1))
    return all_games
