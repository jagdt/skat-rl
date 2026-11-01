import numpy as np
from gymnasium import spaces

from skat_rl._skat_cpp import BatchedFastSkatEnv
from skat_rl.engine.actions import NUM_ACTIONS
from skat_rl.envs.observations import observation_space


class SkatCppBatchedSingleAgentEnv:
    """
    Batched C++ Skat environment for neural-network self-play.

    The batch owns `rollout_size` independent C++ games. A reset starts one
    game per slot without taking any actions. Each `step(actions)` processes
    exactly one supplied action per active game. Observations, masks and belief
    targets belong to `current_players`, which can differ across games.
    Rewards always belong to `learning_player`; episode lengths count only
    that player's decisions. The caller supplies actions for all seats.
    """

    def __init__(self, rollout_size, learning_player=0, fixed_declarer=None, seed=42, full_game=False):
        self.rollout_size = int(rollout_size)
        self.learning_player = int(learning_player)
        self.fixed_declarer = -1 if fixed_declarer is None else int(fixed_declarer)
        self.seed_value = None if seed is None else int(seed)
        self.full_game = full_game
        if self.rollout_size < 1:
            raise ValueError("rollout_size must be at least 1.")
        self.game = BatchedFastSkatEnv(
            self.rollout_size,
            self.learning_player,
            self.fixed_declarer,
            full_game,
        )
        action_dim = int(self.game.action_dim())
        if action_dim != NUM_ACTIONS:
            raise RuntimeError(
                f"The compiled skat_rl._skat_cpp extension reports {action_dim} actions, "
                f"but the current Python code requires {NUM_ACTIONS}. "
                "Rebuild the outdated C++ extension in your active environment: "
                "python -m pip install --no-deps -e . "
                "Then restart the Python process."
            )
        self.observation_space = observation_space()
        self.action_space = spaces.Discrete(action_dim)

    def reset(self, seed=None):
        if seed is None:
            seed = self.seed_value
        self.game.reset_many(self._env_seeds(seed))
        if seed is not None:
            self.seed_value = int(seed) + 1
        return self._state()

    def step(self, actions):
        actions = np.asarray(actions)
        if actions.shape != (self.active_count(),):
            raise ValueError("actions must contain one action per active environment.")
        if actions.size and not np.issubdtype(actions.dtype, np.integer):
            raise ValueError("actions must be integers.")
        result = self.game.step(actions.tolist())
        return self._format_step_result(result)

    def active_count(self):
        return int(self.game.active_count())

    def close(self):
        pass

    def _env_seeds(self, seed):
        if seed is None:
            seed_sequence = np.random.SeedSequence()
        else:
            seed_sequence = np.random.SeedSequence(int(seed))
        return [
            int(child.generate_state(1, dtype=np.uint64)[0])
            for child in seed_sequence.spawn(self.rollout_size)
        ]

    def _state(self):
        return {
            "active_indices": np.asarray(self.game.active_indices(), dtype=np.int64),
            "current_players": np.asarray(self.game.current_players(), dtype=np.int64),
            "declarers": np.asarray(self.game.declarers(), dtype=np.int64),
            "observations": self.game.observations(),
            "action_masks": np.asarray(self.game.action_masks(), dtype=bool),
            "belief_targets": np.asarray(self.game.belief_targets(), dtype=np.int64),
        }

    def _format_step_result(self, result):
        return {
            "env_indices": np.asarray(result["env_indices"], dtype=np.int64),
            "rewards": np.asarray(result["rewards"], dtype=np.float32),
            "terminated": np.asarray(result["terminated"], dtype=bool),
            "completed_env_indices": np.asarray(result["completed_env_indices"], dtype=np.int64),
            "completed_returns": np.asarray(result["completed_returns"], dtype=np.float32),
            "completed_lengths": np.asarray(result["completed_lengths"], dtype=np.int64),
            "active_indices": np.asarray(result["active_indices"], dtype=np.int64),
            "current_players": np.asarray(result["current_players"], dtype=np.int64),
            "declarers": np.asarray(result["declarers"], dtype=np.int64),
            "observations": result["observations"],
            "action_masks": np.asarray(result["action_masks"], dtype=bool),
            "belief_targets": np.asarray(result["belief_targets"], dtype=np.int64),
        }
