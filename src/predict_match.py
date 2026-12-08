"""Interactive & CLI pre-match ATP tennis outcome predictor.

Uses the trained Logistic Regression model and latest 2018-2026 player
snapshots exported by `src/run_pipeline.py` to predict specific matchups
(e.g., Jannik Sinner vs. Novak Djokovic) and display head-to-head stats.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTOR_PATH = PROJECT_ROOT / "results" / "predictor_data.json"


def load_predictor_data(path: Path = PREDICTOR_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_player(players: list[dict], query: str) -> dict:
    q = query.strip().lower()
    exact = [p for p in players if p["name"].lower() == q]
    if exact:
        return exact[0]
    partial = [p for p in players if q in p["name"].lower()]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        partial.sort(key=lambda p: p["rank"])
        return partial[0]
    raise ValueError(f"Player '{query}' not found in active ATP player pool.")


def get_h2h(h2h_map: dict, id_a: int, id_b: int) -> tuple[int, int]:
    if id_a == id_b:
        return 0, 0
    if id_a < id_b:
        wins = h2h_map.get(f"{id_a}_{id_b}", [0, 0])
        return int(wins[0]), int(wins[1])
    wins = h2h_map.get(f"{id_b}_{id_a}", [0, 0])
    return int(wins[1]), int(wins[0])


def predict_matchup(
    data: dict,
    player_a: dict,
    player_b: dict,
    surface: str = "Hard",
    best_of: int = 3,
    tier: str = "A",
) -> dict:
    model = data["model"]
    h2h_a, h2h_b = get_h2h(data["h2h"], player_a["id"], player_b["id"])

    surf = surface if surface in ("Hard", "Clay", "Grass") else "Hard"
    rank_a = max(1.0, float(player_a["rank"]))
    rank_b = max(1.0, float(player_b["rank"]))
    pts_a = max(0.0, float(player_a["rank_pts"]))
    pts_b = max(0.0, float(player_b["rank_pts"]))

    elo_diff = player_a["elo"] - player_b["elo"]
    surf_elo_diff = player_a["surf_elo"][surf] - player_b["surf_elo"][surf]
    age_diff = (
        float(player_a["age"]) - float(player_b["age"])
        if player_a["age"] is not None and player_b["age"] is not None
        else None
    )
    ht_diff = (
        float(player_a["ht"]) - float(player_b["ht"])
        if player_a["ht"] is not None and player_b["ht"] is not None
        else None
    )

    feature_values = {
        "elo_diff": elo_diff,
        "surf_elo_diff": surf_elo_diff,
        "blended_elo_diff": 0.6 * elo_diff + 0.4 * surf_elo_diff,
        "log_rank_diff": math.log(rank_b) - math.log(rank_a),
        "log_pts_diff": math.log1p(pts_a) - math.log1p(pts_b),
        "career_wr_diff": player_a["career_wr"] - player_b["career_wr"],
        "wr_10_diff": player_a["wr_10"] - player_b["wr_10"],
        "wr_25_diff": player_a["wr_25"] - player_b["wr_25"],
        "surf_wr_15_diff": player_a["surf_wr_15"][surf] - player_b["surf_wr_15"][surf],
        "ace_rate_diff": player_a["ace_rate"] - player_b["ace_rate"],
        "df_rate_diff": player_a["df_rate"] - player_b["df_rate"],
        "first_in_diff": player_a["first_in"] - player_b["first_in"],
        "first_won_diff": player_a["first_won"] - player_b["first_won"],
        "second_won_diff": player_a["second_won"] - player_b["second_won"],
        "bp_saved_diff": player_a["bp_saved"] - player_b["bp_saved"],
        "ret_won_diff": player_a["ret_won"] - player_b["ret_won"],
        "h2h_diff": float(h2h_a - h2h_b),
        "exp_diff": math.log1p(player_a["matches_played"]) - math.log1p(player_b["matches_played"]),
        "tourney_load_diff": 0.0,
        "recent_21d_load_diff": 0.0,
        "age_diff": age_diff,
        "ht_diff": ht_diff,
        "a_is_lefty": float(int(player_a["hand"] == "L") - int(player_b["hand"] == "L")),
        "is_best_of_5": float(int(best_of == 5)),
        "is_clay": float(int(surf == "Clay")),
        "is_grass": float(int(surf == "Grass")),
        "is_grand_slam": float(int(tier == "G")),
        "is_masters": float(int(tier == "M")),
    }

    z_logit = float(model["intercept"])
    contributions = []
    for idx, col in enumerate(model["feature_cols"]):
        raw_v = feature_values[col]
        val = model["medians"][idx] if raw_v is None else float(raw_v)
        z = (val - model["scaler_mean"][idx]) / model["scaler_scale"][idx]
        contrib = model["coef"][idx] * z
        z_logit += contrib
        contributions.append({
            "feature": col,
            "label": model["feature_labels"][idx],
            "contribution": contrib,
        })

    prob_a = 1.0 / (1.0 + math.exp(-z_logit))
    contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
    return {
        "player_a": player_a,
        "player_b": player_b,
        "surface": surf,
        "best_of": best_of,
        "tier": tier,
        "h2h": (h2h_a, h2h_b),
        "prob_a": prob_a,
        "prob_b": 1.0 - prob_a,
        "top_drivers": contributions[:5],
    }


def main():
    parser = argparse.ArgumentParser(description="Predict an ATP tennis matchup using the trained ML model.")
    parser.add_argument("player_a", nargs="?", help="First player name (e.g. 'Jannik Sinner')")
    parser.add_argument("player_b", nargs="?", help="Second player name (e.g. 'Novak Djokovic')")
    parser.add_argument("--surface", choices=["Hard", "Clay", "Grass"], default="Hard")
    parser.add_argument("--best-of", type=int, choices=[3, 5], default=3)
    parser.add_argument("--tier", choices=["G", "M", "A"], default="G", help="G=Grand Slam, M=Masters 1000, A=ATP 250/500")
    args = parser.parse_args()

    data = load_predictor_data()
    players = data["players"]

    name_a = args.player_a or input("Player A name (e.g. Jannik Sinner): ").strip()
    name_b = args.player_b or input("Player B name (e.g. Novak Djokovic): ").strip()

    pa = find_player(players, name_a)
    pb = find_player(players, name_b)
    res = predict_matchup(data, pa, pb, surface=args.surface, best_of=args.best_of, tier=args.tier)

    h2h_a, h2h_b = res["h2h"]
    print(f"\n=== {pa['name']} vs. {pb['name']} ({res['surface']}, Best-of-{res['best_of']}) ===")
    print(f"Predicted Win Probability:")
    print(f"  {pa['name']:24s}: {res['prob_a']*100:5.2f}%")
    print(f"  {pb['name']:24s}: {res['prob_b']*100:5.2f}%")
    print(f"\n2018-2026 Head-to-Head: {pa['name']} {h2h_a} - {h2h_b} {pb['name']}")
    print(f"ATP Rank / Pts        : #{pa['rank']} ({pa['rank_pts']}) vs. #{pb['rank']} ({pb['rank_pts']})")
    print(f"Overall Elo           : {pa['elo']} vs. {pb['elo']}")
    print(f"{res['surface']} Elo              : {pa['surf_elo'][res['surface']]} vs. {pb['surf_elo'][res['surface']]}")
    print(f"Last-25 Win Rate      : {pa['wr_25']*100:.1f}% vs. {pb['wr_25']*100:.1f}%")
    print("\nTop Log-Odds Drivers (+ favors Player A, - favors Player B):")
    for d in res["top_drivers"]:
        print(f"  {d['label']:26s}: {d['contribution']:+.3f}")


if __name__ == "__main__":
    main()
