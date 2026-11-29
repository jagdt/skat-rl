"""Evaluate native checkpoints in full Skat games against baselines or other checkpoints.

Each seeded deal is played three times, placing the candidate in each seat.
Candidates share the deals, forehands and opponent random seeds. Scores use the
engine's tournament rules, in score-sheet points rather than scaled RL rewards.
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from skat_rl.agents.heuristic_agent import HeuristicAgent
from skat_rl.agents.ppo_agent import PPOAgent
from skat_rl.agents.random_agent import RandomAgent
from skat_rl.engine.actions import Contract, NUM_ACTIONS
from skat_rl.engine.game import SkatGame
from skat_rl.engine.scoring import REWARD_SCALE, REWARD_SCHEME
from skat_rl.envs.observations import build_observation, contract_id


POSITIONS = ("forehand", "middlehand", "rearhand")
CI_METHOD = "normal approximation over independent deal means; three seats grouped per deal"


def _opponent(name, deal_seed, seat):
    if isinstance(name, PPOAgent):
        # Checkpoint opponents act deterministically, so one instance can fill both seats.
        return name
    if name == "heuristic":
        return HeuristicAgent()
    if name == "random":
        # Independent of candidate identity and evaluation order. Strings avoid
        # Python's randomized hash() and give each physical seat its own stream.
        return RandomAgent(seed=f"skat-evaluation:{deal_seed}:{seat}")
    raise ValueError(f"Unknown opponent: {name}")


def play_game(candidate, opponent, deal_seed, candidate_seat):
    """Play one complete deal; the candidate can also be a baseline agent.

    `opponent` is a baseline name or a loaded checkpoint controlling both other seats.
    """
    if candidate_seat not in range(3):
        raise ValueError("candidate_seat must be 0, 1, or 2.")
    game = SkatGame()
    game.reset(seed=deal_seed, full_game=True)
    agents = [_opponent(opponent, deal_seed, seat) for seat in range(3)]
    agents[candidate_seat] = candidate
    for agent in agents:
        if isinstance(agent, PPOAgent):
            agent.model.eval()
    decisions = 0
    with torch.inference_mode():
        while not game.state.terminated:
            player = game.state.current_player
            legal = game.legal_actions(player)
            agent = agents[player]
            if isinstance(agent, PPOAgent):
                mask = np.zeros(NUM_ACTIONS, dtype=bool)
                mask[legal] = True
                action = agent.act(
                    build_observation(game.state, player), mask, deterministic=True,
                )
            else:
                action = agent.act(game.observe(player), legal)
            result = game.step(action)
            decisions += 1

    state = game.state
    passed_out = bool(result.info.get("passed_out", False))
    outcome = result.info.get("result")
    if outcome is None and not passed_out:
        raise RuntimeError("Completed game has neither a result nor a passed-out flag.")
    role = ("passed_out" if passed_out else
            "declarer" if state.declarer == candidate_seat else "defender")
    declarer_won = None if passed_out else bool(outcome["declarer_won"])
    return {
        "deal_seed": deal_seed,
        "candidate_seat": candidate_seat,
        "forehand": state.forehand,
        "position": POSITIONS[(candidate_seat - state.forehand) % 3],
        "role": role,
        "score": float(result.reward[candidate_seat] * REWARD_SCALE),
        "passed_out": passed_out,
        "declarer": state.declarer,
        "declarer_won": declarer_won,
        "won": None if passed_out else (declarer_won if role == "declarer" else not declarer_won),
        "overbid": False if passed_out else bool(outcome["overbid"]),
        "contract": None if passed_out else Contract(contract_id(state.game_type)).name.lower(),
        "hand": None if passed_out else bool(state.game_type.hand),
        "winning_bid": state.winning_bid,
        "game_value": None if passed_out else outcome["game_value"],
        "declarer_points": None if passed_out else outcome["declarer_points"],
        "defender_points": None if passed_out else outcome["defender_points"],
        "decisions": decisions,
    }


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(rows):
    declarers = [row for row in rows if row["role"] == "declarer"]
    defenders = [row for row in rows if row["role"] == "defender"]
    passed = sum(row["passed_out"] for row in rows)
    declarer_wins = sum(row["won"] for row in declarers)
    defender_wins = sum(row["won"] for row in defenders)
    overbids = sum(row["overbid"] for row in declarers)
    return {
        "games": len(rows),
        "mean_score": _rate(sum(row["score"] for row in rows), len(rows)),
        "declarer_games": len(declarers),
        "defender_games": len(defenders),
        "passed_out_games": passed,
        "declarer_wins": declarer_wins,
        "defender_wins": defender_wins,
        "declarer_overbids": overbids,
        "declarer_rate": _rate(len(declarers), len(rows)),
        "declarer_win_rate": _rate(declarer_wins, len(declarers)),
        "defender_win_rate": _rate(defender_wins, len(defenders)),
        "passed_out_rate": _rate(passed, len(rows)),
        "overbid_rate": _rate(overbids, len(declarers)),
        "declarer_hand_rate": _rate(sum(bool(row["hand"]) for row in declarers), len(declarers)),
    }


def _mean_ci95(values):
    """Approximate mean CI; callers supply one equally weighted value per deal."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return None
    half_width = 1.96 * float(values.std(ddof=1)) / len(values) ** 0.5
    mean = float(values.mean())
    return [mean - half_width, mean + half_width]


def _deal_means(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["deal_seed"]].append(row["score"])
    return [float(np.mean(scores)) for _, scores in sorted(grouped.items())]


def summarize(rows):
    """Rates are conditional on role; passed-out games remain in overall scores."""
    if not rows:
        raise ValueError("Cannot summarize zero games.")
    means = _deal_means(rows)
    return {
        **_metrics(rows),
        "deals": len(means),
        "score_ci95": _mean_ci95(means),
        "contracts": {
            contract.name.lower(): _metrics([
                row for row in rows if row["contract"] == contract.name.lower()
            ]) for contract in Contract
        },
        "positions": {
            position: _metrics([row for row in rows if row["position"] == position])
            for position in POSITIONS
        },
    }


def paired_comparison(rows, reference_rows):
    """Compare matching opponent/deal/seat scores, then group the differences by deal."""
    def indexed(records):
        result = {(row.get("opponent"), row["deal_seed"], row["candidate_seat"]): row for row in records}
        if len(result) != len(records):
            raise ValueError("Duplicate opponent/deal/seat in paired comparison.")
        return result

    candidate = indexed(rows)
    reference = indexed(reference_rows)
    if not candidate or candidate.keys() != reference.keys():
        raise ValueError("Paired comparison requires matching, nonempty deal/seat sets.")
    differences = [
        {"deal_seed": key[1], "score": row["score"] - reference[key]["score"]}
        for key, row in candidate.items()
    ]
    means = _deal_means(differences)
    return {
        "games": len(differences),
        "deals": len(means),
        "mean_score_difference": float(np.mean([row["score"] for row in differences])),
        "score_difference_ci95": _mean_ci95(means),
    }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _percent(value):
    return "n/a" if value is None else f"{value:.1%}"


def _interval(value):
    return "n/a (one deal)" if value is None else f"[{value[0]:.2f}, {value[1]:.2f}]"


def evaluate(args):
    if args.deals < 1 or args.torch_threads < 1 or args.progress_every < 0 or args.seed < 0:
        raise ValueError("deals and torch-threads must be positive; seed and progress-every nonnegative.")
    paths = [Path(path) for path in args.model]
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Supply at least one checkpoint, without duplicates.")
    opponent_paths = [Path(path) for path in args.opponent_model or []]
    if len({path.resolve() for path in opponent_paths}) != len(opponent_paths):
        raise ValueError("Supply opponent checkpoints without duplicates.")
    baseline_opponents = args.opponents
    if baseline_opponents is None:
        baseline_opponents = [] if opponent_paths else ["random", "heuristic"]
    if len(set(baseline_opponents)) != len(baseline_opponents):
        raise ValueError("Supply distinct opponent types.")
    if any(name not in ("random", "heuristic") for name in baseline_opponents):
        raise ValueError("Opponents must be random or heuristic.")
    if not baseline_opponents and not opponent_paths:
        raise ValueError("Supply at least one opponent type or opponent checkpoint.")
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}. Choose a new directory.")
    torch.set_num_threads(args.torch_threads)
    candidates = {}
    checkpoints = []
    for path in paths:
        # Use absolute paths as unambiguous candidate IDs, even for equal filenames.
        label = str(path.resolve())
        candidates[label] = _load_checkpoint(path, args.device)
        checkpoints.append({"candidate": label, "sha256": _sha256(path)})
    opponents = {name: name for name in baseline_opponents}
    for path in opponent_paths:
        label = str(path.resolve())
        opponents[label] = candidates.get(label) or _load_checkpoint(path, args.device)
        checkpoints.append({"opponent": label, "sha256": _sha256(path)})
    if not args.no_baselines:
        candidates["heuristic"] = HeuristicAgent()

    config = {
        "args": vars(args),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoints": checkpoints,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "full_game": True,
        "deterministic": True,
        "seats_per_deal": 3,
        "score_unit": "tournament points per game (RL reward multiplied by 100)",
        "reward_scheme": REWARD_SCHEME,
        "ci_method": CI_METHOD,
        "opponent_seed_scheme": "skat-evaluation:{deal_seed}:{absolute_seat}",
    }
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "config.json", config)
    grouped = defaultdict(list)
    total_games = args.deals * 3 * len(candidates) * len(opponents)
    completed = 0
    started = time.monotonic()
    print(f"Evaluating {len(candidates)} candidates: {total_games} games "
          f"({args.deals} distinct deals, each in all three seats per matchup).", flush=True)
    with open(output / "games.csv", "w", newline="", encoding="utf-8") as handle:
        writer = None
        for opponent_label, opponent in opponents.items():
            for label, candidate in candidates.items():
                print(f"Candidate {label} vs two {opponent_label} players", flush=True)
                for deal_seed in range(args.seed, args.seed + args.deals):
                    for seat in range(3):
                        try:
                            row = play_game(candidate, opponent, deal_seed, seat)
                        except Exception as error:
                            raise RuntimeError(
                                f"Evaluation failed: candidate={label}, opponent={opponent_label}, "
                                f"deal_seed={deal_seed}, seat={seat}. "
                                f"Partial results are in {output / 'games.csv'}. {error}"
                            ) from error
                        row = {"candidate": label, "opponent": opponent_label, **row}
                        grouped[label, opponent_label].append(row)
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        completed += 1
                        if args.progress_every and completed % args.progress_every == 0:
                            elapsed = time.monotonic() - started
                            print(f"Games {completed}/{total_games} | {elapsed:.1f}s | "
                                  f"{completed / max(elapsed, 1e-9):.1f} games/s", flush=True)
                    handle.flush()

    matchups = []
    for (label, opponent), rows in grouped.items():
        metrics = summarize(rows)
        matchups.append({"candidate": label, "opponent": opponent, **metrics})
        print(f"\n{label} vs {opponent}: mean score {metrics['mean_score']:.2f} "
              f"(approx. 95% CI {_interval(metrics['score_ci95'])})\n"
              f"  Declarer {metrics['declarer_games']}/{metrics['games']} "
              f"({_percent(metrics['declarer_rate'])}), wins {_percent(metrics['declarer_win_rate'])}; "
              f"defender wins {_percent(metrics['defender_win_rate'])}\n"
              f"  Passed out {_percent(metrics['passed_out_rate'])}; "
              f"overbid as declarer {_percent(metrics['overbid_rate'])}", flush=True)
    comparisons = []
    for opponent in opponents:
        for label, reference in combinations(candidates, 2):
            stats = paired_comparison(grouped[label, opponent], grouped[reference, opponent])
            comparisons.append({"candidate": label, "reference": reference, "opponent": opponent, **stats})
            print(f"\n{label} minus {reference}, both vs {opponent}: "
                  f"{stats['mean_score_difference']:+.2f} points/game "
                  f"(paired approx. 95% CI {_interval(stats['score_difference_ci95'])})", flush=True)
    summary = {
        "total_games": completed,
        "elapsed_seconds": time.monotonic() - started,
        "score_unit": config["score_unit"],
        "ci_method": CI_METHOD,
        "matchups": matchups,
        "comparisons": comparisons,
    }
    if len(opponents) > 1:
        summary.update(_overall_ranking(grouped, candidates, opponents))
    _write_json(output / "summary.json", summary)
    print(f"\nResults saved to {output}", flush=True)
    return summary


def _overall_ranking(grouped, candidates, opponents):
    """Pool every opponent; all candidates face the same opponents on the same deals."""
    pooled = {label: [row for opponent in opponents for row in grouped[label, opponent]] for label in candidates}
    overall = sorted(
        ({"candidate": label, **summarize(rows)} for label, rows in pooled.items()),
        key=lambda item: item["mean_score"], reverse=True,
    )
    print(f"\nOverall ranking over {len(opponents)} opponents:", flush=True)
    for rank, item in enumerate(overall, start=1):
        print(f"  {rank}. {item['candidate']}: {item['mean_score']:.2f} "
              f"(approx. 95% CI {_interval(item['score_ci95'])})", flush=True)
    comparisons = []
    for label, reference in combinations(candidates, 2):
        stats = paired_comparison(pooled[label], pooled[reference])
        comparisons.append({"candidate": label, "reference": reference, **stats})
        print(f"\n{label} minus {reference}, all opponents: "
              f"{stats['mean_score_difference']:+.2f} points/game "
              f"(paired approx. 95% CI {_interval(stats['score_difference_ci95'])})", flush=True)
    return {"overall": overall, "overall_comparisons": comparisons}


def _load_checkpoint(path, device):
    agent = PPOAgent.load(path, device=device)
    agent.model.eval()
    if agent.config.action_dim != NUM_ACTIONS:
        raise ValueError(f"{path}: full-game evaluation requires {NUM_ACTIONS} actions.")
    return agent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True,
                        help="Native pretrained/PPO .pt checkpoint; repeat to compare checkpoints.")
    parser.add_argument("--output-dir", required=True, help="New directory for CSV and JSON results.")
    parser.add_argument("--deals", type=int, default=1000,
                        help="Distinct deals per matchup, each repeated in all three seats (default: 100).")
    parser.add_argument("--seed", type=int, default=12345, help="First deal seed (default: 12345).")
    parser.add_argument("--opponents", nargs="*", choices=("random", "heuristic"), default=None,
                        help="Baselines controlling both other seats (default: random and heuristic, "
                             "or none when --opponent-model is given).")
    parser.add_argument("--opponent-model", action="append",
                        help="Checkpoint controlling both other seats; repeat for several opponents.")
    parser.add_argument("--no-baselines", action="store_true",
                        help="Skip the heuristic candidate reference runs.")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda (default: cpu).")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=100,
                        help="Print progress every N games; 0 disables progress messages.")
    return parser.parse_args(argv)


def main():
    evaluate(parse_args())


if __name__ == "__main__":
    main()
