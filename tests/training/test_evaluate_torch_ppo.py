import csv
import io
import json
import math
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from skat_rl.agents.heuristic_agent import HeuristicAgent
from skat_rl.agents.ppo_agent import PPOAgent, PPOConfig
from skat_rl.engine.actions import Contract
from skat_rl.engine.game import SkatGame
from skat_rl.engine.state import Phase
from skat_rl.envs.observations import OBSERVATION_SPECS, observation_space
from skat_rl.training import evaluate_torch_ppo
from skat_rl.training.train_supervised import save_pretrained


class PassAgent:
    def act(self, observation, legal_actions):
        assert observation["phase"] == Phase.BIDDING
        assert len(observation["own_hand"]) == 10
        assert "hands" not in observation
        assert set(legal_actions) == {0, 1}
        return 0


def _row(seed, seat, score, role, won, *, contract="clubs", overbid=False):
    passed_out = role == "passed_out"
    return {
        "deal_seed": seed,
        "candidate_seat": seat,
        "forehand": 0,
        "position": ("forehand", "middlehand", "rearhand")[seat],
        "score": score,
        "role": role,
        "passed_out": passed_out,
        "declarer": -1 if passed_out else seat if role == "declarer" else (seat + 1) % 3,
        "declarer_won": None if passed_out else won if role == "declarer" else not won,
        "won": won,
        "overbid": overbid,
        "contract": None if passed_out else contract,
        "hand": None if passed_out else False,
        "winning_bid": 0 if passed_out else 18,
        "game_value": None if passed_out else 24,
        "declarer_points": None if passed_out else 70,
        "defender_points": None if passed_out else 50,
        "decisions": 1 if passed_out else 15,
    }


def _example_rows():
    return [
        _row(10, 0, 90, "declarer", True),
        _row(10, 1, 40, "defender", True),
        _row(10, 2, 0, "passed_out", None),
        _row(11, 0, -110, "declarer", False, contract="null", overbid=True),
        _row(11, 1, 0, "defender", False, contract="null"),
        _row(11, 2, 0, "passed_out", None),
    ]


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)

    def patch_object(self, target, attribute, value):
        patcher = patch.object(target, attribute, value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_all_pass_is_a_zero_score_game_without_a_contract(self):
        for seat in [0, 1, 2]:
            with self.subTest(seat=seat):
                self.patch_object(evaluate_torch_ppo, "HeuristicAgent", PassAgent)
                row = evaluate_torch_ppo.play_game(PassAgent(), "heuristic", 17, seat)
                assert row["deal_seed"] == 17
                assert row["candidate_seat"] == seat
                assert row["role"] == "passed_out"
                assert row["passed_out"] is True
                assert row["score"] == 0
                assert row["declarer"] == -1
                assert row["declarer_won"] is row["won"] is None
                assert row["contract"] is row["hand"] is row["game_value"] is None
                assert row["declarer_points"] is row["defender_points"] is None
                assert row["overbid"] is False

    def test_play_game_uses_full_deals_and_unscaled_tournament_scores(self):
        for opponent in ["random", "heuristic"]:
            with self.subTest(opponent=opponent):

                class RecordingGame(SkatGame):
                    instances = []

                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.initial_deal = None
                        self.last_result = None
                        self.instances.append(self)

                    def reset(self, *args, **kwargs):
                        state = super().reset(*args, **kwargs)
                        assert state.phase == Phase.BIDDING
                        self.initial_deal = ([set(hand) for hand in state.hands], list(state.skat), state.forehand)
                        return state

                    def step(self, action):
                        self.last_result = super().step(action)
                        return self.last_result
                self.patch_object(evaluate_torch_ppo, "SkatGame", RecordingGame)
                rows = [evaluate_torch_ppo.play_game(HeuristicAgent(), opponent, 17, seat) for seat in range(3)]
                assert len(RecordingGame.instances) == 3
                deals = [game.initial_deal for game in RecordingGame.instances]
                assert deals[0] == deals[1] == deals[2]
                assert {row["position"] for row in rows} == {"forehand", "middlehand", "rearhand"}
                for seat, (row, game) in enumerate(zip(rows, RecordingGame.instances)):
                    terminal = game.last_result
                    assert terminal.terminated
                    np.testing.assert_allclose(row["score"], terminal.reward[seat] * 100)
                    assert not row["passed_out"]
                    result = terminal.info["result"]
                    declarer_won = result["declarer_won"]
                    assert row["declarer_won"] == declarer_won
                    assert row["game_value"] == result["game_value"]
                    assert row["overbid"] == result["overbid"]
                    if game.state.declarer == seat:
                        assert row["role"] == "declarer"
                        assert row["won"] == declarer_won
                        expected = result["game_value"] + 50 if declarer_won else -2 * result["game_value"] - 50
                    else:
                        assert row["role"] == "defender"
                        assert row["won"] != declarer_won
                        expected = 0 if declarer_won else 40
                    np.testing.assert_allclose(row["score"], expected)

    def test_random_opponents_are_reproducible_independent_of_run_order(self):
        expected = evaluate_torch_ppo.play_game(HeuristicAgent(), "random", 42, 1)
        evaluate_torch_ppo.play_game(HeuristicAgent(), "random", 43, 2)
        evaluate_torch_ppo.play_game(HeuristicAgent(), "heuristic", 42, 0)
        assert evaluate_torch_ppo.play_game(HeuristicAgent(), "random", 42, 1) == expected

    def test_null_loss_ends_early_and_uses_contract_result(self):
        class FixedForehandGame(SkatGame):
            def reset(self, **kwargs):
                return super().reset(**kwargs, forehand=0)

        class NullPolicy:
            def act(self, observation, legal_actions):
                phase = observation["phase"]
                if phase == Phase.BIDDING:
                    return int(observation["player_id"] == 0)
                if phase == Phase.PICKUP_DECISION:
                    return 1
                if phase == Phase.CONTRACT_SELECTION:
                    return int(Contract.NULL)
                return min(legal_actions)

        self.patch_object(evaluate_torch_ppo, "SkatGame", FixedForehandGame)
        self.patch_object(evaluate_torch_ppo, "HeuristicAgent", NullPolicy)
        row = evaluate_torch_ppo.play_game(NullPolicy(), "heuristic", 17, 0)

        assert row["contract"] == "null"
        assert row["hand"] is True
        assert row["role"] == "declarer"
        assert row["won"] is False
        assert row["score"] == -120
        assert row["game_value"] == 35
        assert row["decisions"] < 30

    def test_overbid_is_a_loss_even_after_winning_all_card_points(self):
        class AllTrumpsGame(SkatGame):
            def reset(self, **kwargs):
                # Ten trumps in declarer's hand, remaining trump in the Skat.
                declarer = [7, 15, 23, 31, 24, 25, 26, 27, 28, 29]
                skat = [30, 6]
                rest = sorted(set(range(32)) - set(declarer + skat))
                return self.reset_full_from_deal([declarer, rest[:10], rest[10:]], skat, 0)

        class OverbidPolicy:
            def act(self, observation, legal_actions):
                phase = observation["phase"]
                if phase in (Phase.BIDDING, Phase.PICKUP_DECISION):
                    return 1
                if phase == Phase.CONTRACT_SELECTION:
                    return int(Contract.DIAMONDS)
                return min(legal_actions)

        self.patch_object(evaluate_torch_ppo, "SkatGame", AllTrumpsGame)
        self.patch_object(evaluate_torch_ppo, "HeuristicAgent", OverbidPolicy)
        row = evaluate_torch_ppo.play_game(OverbidPolicy(), "heuristic", 17, 0)

        assert row["declarer_points"] == 120
        assert row["winning_bid"] == 264
        assert row["overbid"] is True
        assert row["won"] is False
        assert row["score"] == -590
        assert row["game_value"] == 270

    def test_summary_keeps_passed_deals_and_clusters_uncertainty_by_original_deal(self):
        rows = _example_rows()
        summary = evaluate_torch_ppo.summarize(rows)
        assert summary["games"] == 6
        assert summary["deals"] == 2
        np.testing.assert_allclose(summary["mean_score"], 20 / 6)
        deal_means = np.array([130 / 3, -110 / 3])
        half_width = 1.96 * deal_means.std(ddof=1) / math.sqrt(2)
        np.testing.assert_allclose(
            summary["score_ci95"],
            [deal_means.mean() - half_width, deal_means.mean() + half_width],
        )
        assert summary["declarer_games"] == summary["defender_games"] == summary["passed_out_games"] == 2
        assert summary["declarer_rate"] == summary["passed_out_rate"]
        np.testing.assert_allclose(summary["passed_out_rate"], 1 / 3)
        assert summary["declarer_win_rate"] == summary["defender_win_rate"] == 0.5
        assert summary["overbid_rate"] == 0.5
        assert summary["contracts"]["clubs"]["games"] == 2
        assert summary["contracts"]["null"]["games"] == 2
        assert summary["positions"]["rearhand"]["passed_out_games"] == 2

    def test_single_deal_does_not_claim_a_confidence_interval_or_undefined_win_rate(self):
        summary = evaluate_torch_ppo.summarize([_row(10, seat, 0, "passed_out", None) for seat in range(3)])
        assert summary["mean_score"] == 0
        assert summary["score_ci95"] is None
        assert summary["declarer_win_rate"] is None
        assert summary["defender_win_rate"] is None
        assert summary["overbid_rate"] is None

    def test_paired_comparison_matches_deal_and_seat_before_aggregating(self):
        rows = _example_rows()
        references = [
            dict(row, score=row["score"] - (20 if row["deal_seed"] == 10 else 40))
            for row in reversed(rows)
        ]
        result = evaluate_torch_ppo.paired_comparison(rows, references)
        assert result["games"] == 6
        assert result["deals"] == 2
        np.testing.assert_allclose(result["mean_score_difference"], 30)
        np.testing.assert_allclose(result["score_difference_ci95"], [30 - 19.6, 30 + 19.6])

    def test_paired_comparison_rejects_unmatched_or_duplicate_games(self):
        for mismatch in ["missing", "different_seed", "duplicate"]:
            with self.subTest(mismatch=mismatch):
                rows = _example_rows()
                references = [dict(row) for row in rows]
                if mismatch == "missing":
                    references.pop()
                elif mismatch == "different_seed":
                    references[0]["deal_seed"] = 99
                else:
                    references.append(dict(references[0]))
                with self.assertRaises(ValueError):
                    evaluate_torch_ppo.paired_comparison(rows, references)

    def test_checkpoint_evaluation_runs_all_four_matchups_and_preserves_weights(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            agent = PPOAgent(PPOConfig(
                action_dim=66, architecture="transformer", transformer_dim=16,
                transformer_layers=1, transformer_heads=2, transformer_ff_dim=32,
                transformer_dropout=0.5,
            ), device="cpu")
            checkpoint = self.tmp_path / "pretrained.pt"
            save_pretrained(agent, checkpoint, epoch=1)
            before = checkpoint.read_bytes()
            observed_phases = set()
            original_act = PPOAgent.act

            def checked_act(self, observation, action_mask=None, deterministic=False):
                assert deterministic
                assert not self.model.training
                assert observation.keys() == OBSERVATION_SPECS.keys()
                assert observation_space().contains(observation)
                assert action_mask.shape == (66,)
                assert action_mask.dtype == np.bool_
                observed_phases.add(int(observation["phase"]))
                action = original_act(self, observation, action_mask, deterministic)
                assert action_mask[action]
                return action
            self.patch_object(PPOAgent, "act", checked_act)
            output = self.tmp_path / "evaluation"
            args = evaluate_torch_ppo.parse_args([
                "--model", str(checkpoint), "--deals", "1", "--seed", "17",
                "--output-dir", str(output), "--device", "cpu", "--torch-threads", "1",
            ])
            with redirect_stdout(io.StringIO()):
                evaluate_torch_ppo.evaluate(args)
            assert checkpoint.read_bytes() == before
            assert Phase.BIDDING in observed_phases
            assert isinstance(json.loads((output / "config.json").read_text()), dict)
            with (output / "games.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == 12
            matchups = defaultdict(list)
            for row in rows:
                matchups[row["candidate"], row["opponent"]].append(row)
            assert set(matchups) == {
                (candidate, opponent)
                for candidate in (str(checkpoint), "heuristic")
                for opponent in ("random", "heuristic")
            }
            for games in matchups.values():
                assert {int(row["candidate_seat"]) for row in games} == {0, 1, 2}
                assert len({row["deal_seed"] for row in games}) == 1
                assert {row["position"] for row in games} == {"forehand", "middlehand", "rearhand"}
            assert len({row["deal_seed"] for row in rows}) == 1
            summary = json.loads((output / "summary.json").read_text())
            assert len(summary["matchups"]) == 4
            assert all((item["games"] == 3 and item["deals"] == 1 for item in summary["matchups"]))
            assert len(summary["comparisons"]) == 2
        finally:
            torch.set_num_threads(previous_threads)

    def test_checkpoints_play_as_opponents_and_are_ranked_over_all_opponents(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            checkpoints = []
            for name in ("old", "new"):
                agent = PPOAgent(PPOConfig(
                    action_dim=66, architecture="transformer", transformer_dim=16,
                    transformer_layers=1, transformer_heads=2, transformer_ff_dim=32,
                ), device="cpu")
                checkpoints.append(self.tmp_path / f"{name}.pt")
                agent.save(checkpoints[-1])
            output = self.tmp_path / "evaluation"
            args = evaluate_torch_ppo.parse_args([
                "--model", str(checkpoints[0]), "--model", str(checkpoints[1]),
                "--opponent-model", str(checkpoints[0]), "--opponent-model", str(checkpoints[1]),
                "--no-baselines", "--deals", "1", "--seed", "5",
                "--output-dir", str(output), "--torch-threads", "1",
            ])
            with redirect_stdout(io.StringIO()):
                summary = evaluate_torch_ppo.evaluate(args)

            labels = {str(path.resolve()) for path in checkpoints}
            with (output / "games.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == 12
            assert {(row["candidate"], row["opponent"]) for row in rows} == {
                (candidate, opponent) for candidate in labels for opponent in labels
            }
            assert {item["candidate"] for item in summary["overall"]} == labels
            assert all(item["games"] == 6 and item["deals"] == 1 for item in summary["overall"])
            scores = [item["mean_score"] for item in summary["overall"]]
            assert scores == sorted(scores, reverse=True)
            assert len(summary["overall_comparisons"]) == 1
            assert summary["overall_comparisons"][0]["games"] == 6
            config = json.loads((output / "config.json").read_text())
            assert sum("opponent" in checkpoint for checkpoint in config["checkpoints"]) == 2
        finally:
            torch.set_num_threads(previous_threads)

    def test_opponent_checkpoints_replace_default_baseline_opponents(self):
        def opponents(*arguments):
            args = evaluate_torch_ppo.parse_args([
                "--model", "a.pt", "--output-dir", str(self.tmp_path / "-".join(["out", *arguments])),
                *arguments,
            ])
            seen = []

            def fake_play_game(candidate, opponent, deal_seed, seat):
                seen.append(opponent if isinstance(opponent, str) else "checkpoint")
                raise StopIteration

            self.patch_object(evaluate_torch_ppo, "_load_checkpoint", lambda path, device: object.__new__(PPOAgent))
            self.patch_object(evaluate_torch_ppo, "_sha256", lambda path: "hash")
            self.patch_object(evaluate_torch_ppo, "play_game", fake_play_game)
            with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                evaluate_torch_ppo.evaluate(args)
            return seen[0]

        assert opponents() == "random"
        assert opponents("--opponent-model", "b.pt") == "checkpoint"
        assert opponents("--opponent-model", "b.pt", "--opponents", "heuristic") == "heuristic"

    def test_duplicate_checkpoint_paths_are_rejected_before_writing_results(self):
        checkpoint = self.tmp_path / "model.pt"
        output = self.tmp_path / "evaluation"
        args = evaluate_torch_ppo.parse_args([
            "--model", str(checkpoint), "--model", str(checkpoint.parent / "." / checkpoint.name),
            "--output-dir", str(output),
        ])

        with self.assertRaisesRegex(ValueError, "duplicates"):
            evaluate_torch_ppo.evaluate(args)
        assert not output.exists()

    def test_existing_output_is_preserved(self):
        output = self.tmp_path / "evaluation"
        output.mkdir()
        existing = output / "games.csv"
        existing.write_text("previous results\n")
        args = evaluate_torch_ppo.parse_args([
            "--model", str(self.tmp_path / "model.pt"), "--output-dir", str(output),
        ])

        with self.assertRaises(FileExistsError):
            evaluate_torch_ppo.evaluate(args)
        assert existing.read_text() == "previous results\n"
