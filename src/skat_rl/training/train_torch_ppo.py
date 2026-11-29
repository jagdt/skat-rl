import argparse
import csv
import json
import math
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from skat_rl.agents.ppo_agent import PPOAgent, PPOConfig, RolloutBatch, RolloutBuffer
from skat_rl.envs.observations import index_observations, stack_observations
from skat_rl.envs.skat_python_env import SkatSingleAgentEnv
from skat_rl.envs.skat_cpp_batched_env import SkatCppBatchedSingleAgentEnv


def main():
    args = _parse_args()
    if not args.card_play_only and args.fixed_declarer not in (None, -1):
        raise ValueError("--fixed-declarer requires --card-play-only.")
    if args.architecture == "mlp" and args.use_belief:
        raise ValueError("--belief requires --architecture transformer.")
    if args.opponent_model is not None and args.env != "cpp":
        raise ValueError("--opponent-model requires --env cpp.")
    if args.env == "cpp":
        if args.opponent_model is None:
            raise ValueError("--env cpp requires --opponent-model. Use --env python for heuristic opponents.")
        if args.rollout_size < 1:
            raise ValueError("--rollout-size must be at least 1")
        if args.snapshot_interval < 0:
            raise ValueError("--snapshot-interval must be at least 0")
        if args.max_snapshots < 1:
            raise ValueError("--max-snapshots must be at least 1")
        if not 0.0 <= args.latest_opponent_prob <= 1.0:
            raise ValueError("--latest-opponent-prob must be between 0 and 1")
    else:
        if args.n_envs < 1:
            raise ValueError("--n-envs must be at least 1")
        if args.rollout_steps < 1:
            raise ValueError("--rollout-steps must be at least 1")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"torch_ppo_skat_player{args.learning_player}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.env == "cpp":
        envs = SkatCppBatchedSingleAgentEnv(
            rollout_size=args.rollout_size,
            learning_player=args.learning_player,
            fixed_declarer=args.fixed_declarer,
            seed=args.seed,
            full_game=not args.card_play_only,
        )
    else:
        envs = [
            _make_env(args, env_index)
            for env_index in range(args.n_envs)
        ]

    try:
        if args.env == "cpp":
            action_dim = int(envs.action_space.n)
        else:
            action_dim = int(envs[0].action_space.n)

        config = PPOConfig(
            action_dim=action_dim,
            architecture=args.architecture,
            use_belief=args.use_belief,
            hidden_sizes=tuple(args.hidden_sizes),
            activation=args.activation,
            transformer_dim=args.transformer_dim,
            transformer_layers=args.transformer_layers,
            transformer_heads=args.transformer_heads,
            transformer_ff_dim=args.transformer_ff_dim,
            transformer_dropout=args.transformer_dropout,
            belief_coef=args.belief_coef,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_coef=args.clip_coef,
            value_coef=args.value_coef,
            entropy_coef=args.entropy_coef,
            max_grad_norm=args.max_grad_norm,
            update_epochs=args.update_epochs,
            minibatch_size=args.minibatch_size,
            target_kl=args.target_kl,
        )

        if args.continue_model is None:
            agent = initialize_agent(config, args.init_model, args.device)
            global_step = 0
        else:
            agent = PPOAgent.load(args.continue_model, device=args.device)
            global_step = 0
            if agent.config.action_dim != action_dim:
                raise ValueError("Checkpoint action dimension does not match the env.")
            if args.use_belief and agent.config.architecture != "transformer":
                raise ValueError("--belief requires a transformer checkpoint.")
            if (
                args.use_belief is True
                and agent.config.architecture == "transformer"
                and not agent.config.use_belief
            ):
                raise ValueError("--belief cannot enable belief in an existing checkpoint.")

        _save_config(output_dir, args, agent.config)
        if args.env == "cpp":
            pool = OpponentPool(
                args.opponent_model, agent.config, agent.device,
                max_snapshots=args.max_snapshots, latest_prob=args.latest_opponent_prob,
            )
            _train_cpp_batched(agent, envs, args, output_dir, global_step, pool)
        else:
            _train_python(agent, envs, args, output_dir, global_step)
    finally:
        if args.env == "cpp":
            envs.close()
        else:
            for env in envs:
                env.close()

    print(f"Saved PyTorch PPO training run to {output_dir}")


def _train_python(agent, envs, args, output_dir, global_step):
    observations = []
    episode_returns = [0.0 for _ in envs]
    episode_lengths = [0 for _ in envs]
    completed_episodes = []

    for env_index, env in enumerate(envs):
        observation, _ = env.reset(seed=_env_seed(args.seed, env_index))
        observations.append(observation)

    observations = stack_observations(observations)
    dones = np.zeros(len(envs), dtype=np.float32)
    rollout = RolloutBuffer(
        args.rollout_steps,
        len(envs),
        agent.config.action_dim,
        use_belief=agent.config.architecture == "transformer" and agent.config.use_belief,
    )
    rollout_timesteps = args.rollout_steps * len(envs)
    updates = max(math.ceil(args.total_timesteps / rollout_timesteps), 1)
    metrics_path = output_dir / "metrics.csv"

    with open(metrics_path, "w", encoding="utf-8", newline="") as metrics_file:
        writer = csv.DictWriter(
            metrics_file,
            fieldnames=[
                "update",
                "total_timesteps",
                "mean_episode_return",
                "mean_episode_length",
                "loss",
                "policy_loss",
                "value_loss",
                "belief_loss",
                "belief_accuracy",
                "entropy",
                "approx_kl",
                "clip_fraction",
                "explained_variance",
            ],
        )
        writer.writeheader()

        for update in range(1, updates + 1):
            for step in range(args.rollout_steps):
                action_masks = np.asarray(
                    [env.action_masks() for env in envs],
                    dtype=bool,
                )
                belief_targets = None
                if rollout.belief_targets is not None:
                    belief_targets = np.asarray(
                        [env.belief_targets() for env in envs],
                        dtype=np.int64,
                    )
                actions, log_probs, values = agent.get_action_and_value(observations, action_masks)

                next_observations = []
                rewards = np.zeros(len(envs), dtype=np.float32)
                next_dones = np.zeros(len(envs), dtype=np.float32)

                for env_index, (env, action) in enumerate(zip(envs, actions)):
                    next_observation, reward, terminated, truncated, _ = env.step(int(action))
                    done = terminated or truncated
                    rewards[env_index] = float(reward)
                    next_dones[env_index] = float(done)
                    episode_returns[env_index] += float(reward)
                    episode_lengths[env_index] += 1
                    global_step += 1

                    if done:
                        completed_episodes.append(
                            {
                                "return": episode_returns[env_index],
                                "length": episode_lengths[env_index],
                                "global_step": global_step,
                            }
                        )
                        episode_returns[env_index] = 0.0
                        episode_lengths[env_index] = 0
                        next_observation, _ = env.reset()

                    next_observations.append(next_observation)

                rollout.add(
                    step,
                    observations,
                    actions,
                    log_probs,
                    rewards,
                    dones,
                    values,
                    action_masks,
                    belief_targets,
                )
                observations = stack_observations(next_observations)
                dones = next_dones

            last_values = agent.get_values(observations)
            rollout.compute_returns_and_advantages(
                last_values,
                dones,
                agent.config.gamma,
                agent.config.gae_lambda,
            )
            metrics = agent.update(rollout.flatten())

            recent_episodes = completed_episodes[-100:]
            mean_return = _mean([episode["return"] for episode in recent_episodes])
            mean_length = _mean([episode["length"] for episode in recent_episodes])
            row = {
                "update": update,
                "total_timesteps": global_step,
                "mean_episode_return": mean_return,
                "mean_episode_length": mean_length,
                **metrics,
            }
            writer.writerow(row)
            metrics_file.flush()

            if update % args.log_interval == 0 or update == 1:
                print(
                    f"update={update}/{updates} "
                    f"steps={global_step} "
                    f"mean_return={mean_return:.3f} "
                    f"loss={metrics.get('loss', 0.0):.4f}"
                )

            if update % args.save_interval == 0 or update == updates:
                agent.save(output_dir / "model.pt")

    _save_episode_history(output_dir, completed_episodes)


def _train_cpp_batched(agent, env, args, output_dir, global_step, pool):
    completed_episodes = []
    update = 0
    rng = np.random.default_rng(args.seed)
    metrics_path = output_dir / "metrics.csv"
    pool.save(output_dir / "pool.json")

    with open(metrics_path, "w", encoding="utf-8", newline="") as metrics_file:
        writer = csv.DictWriter(
            metrics_file,
            fieldnames=[
                "update",
                "total_timesteps",
                "mean_episode_return",
                "mean_episode_length",
                "loss",
                "policy_loss",
                "value_loss",
                "belief_loss",
                "belief_accuracy",
                "entropy",
                "approx_kl",
                "clip_fraction",
                "explained_variance",
            ],
        )
        writer.writeheader()

        while global_step < args.total_timesteps:
            update += 1
            rollout, episodes, global_step = _collect_cpp_batched_rollout(
                agent,
                env,
                global_step,
                pool.agents,
                rng,
                pool.probabilities(),
            )
            pool_ids = pool.ids
            for episode in episodes:
                episode["opponent"] = pool_ids[episode["opponent"]]
            completed_episodes.extend(episodes)
            metrics = agent.update(rollout)

            recent_episodes = completed_episodes[-100:]
            mean_return = _mean([episode["return"] for episode in recent_episodes])
            mean_length = _mean([episode["length"] for episode in recent_episodes])
            row = {
                "update": update,
                "total_timesteps": global_step,
                "mean_episode_return": mean_return,
                "mean_episode_length": mean_length,
                **metrics,
            }
            writer.writerow(row)
            metrics_file.flush()

            if update % args.log_interval == 0 or update == 1:
                print(
                    f"update={update} "
                    f"steps={global_step} "
                    f"mean_return={mean_return:.3f} "
                    f"loss={metrics.get('loss', 0.0):.4f}"
                )

            if update % args.save_interval == 0:
                agent.save(output_dir / "model.pt")

            if args.snapshot_interval and update % args.snapshot_interval == 0:
                snapshot_path = output_dir / "snapshots" / f"update_{update:06d}.pt"
                agent.save(snapshot_path)
                pool.add_snapshot(snapshot_path, update)
                pool.save(output_dir / "pool.json")

        agent.save(output_dir / "model.pt")

    _save_episode_history(output_dir, completed_episodes)


def _collect_cpp_batched_rollout(agent, env, global_step, opponents, rng=None, opponent_probs=None):
    state = env.reset()
    use_belief = agent.config.architecture == "transformer" and agent.config.use_belief
    trajectories = {
        int(env_index): _empty_trajectory(use_belief)
        for env_index in state["active_indices"]
    }
    # One pool member controls both non-learning seats for a whole game.
    rng = np.random.default_rng() if rng is None else rng
    if opponent_probs is None:
        opponent_ids = rng.integers(len(opponents), size=env.rollout_size)
    else:
        opponent_ids = rng.choice(len(opponents), size=env.rollout_size, p=opponent_probs)
    completed_episodes = []

    while len(state["active_indices"]) > 0:
        active_indices = state["active_indices"]
        learner_rows = np.flatnonzero(state["current_players"] == env.learning_player)
        observations = index_observations(state["observations"], learner_rows)
        action_masks = state["action_masks"][learner_rows]
        actions = np.empty(len(active_indices), dtype=np.int64)
        if len(learner_rows):
            learner_actions, log_probs, values = agent.get_action_and_value(observations, action_masks)
            actions[learner_rows] = learner_actions
        row_opponent_ids = opponent_ids[active_indices]
        for opponent_id, opponent in enumerate(opponents):
            opponent_rows = np.flatnonzero(
                (state["current_players"] != env.learning_player) & (row_opponent_ids == opponent_id)
            )
            if len(opponent_rows):
                actions[opponent_rows], _, _ = opponent.get_action_and_value(
                    index_observations(state["observations"], opponent_rows), state["action_masks"][opponent_rows],
                )

        for batch_index, row_index in enumerate(learner_rows):
            env_index = int(active_indices[row_index])
            trajectory = trajectories[env_index]
            trajectory["observations"].append(index_observations(observations, batch_index))
            trajectory["actions"].append(int(actions[row_index]))
            trajectory["log_probs"].append(float(log_probs[batch_index]))
            trajectory["rewards"].append(0.0)
            trajectory["dones"].append(0.0)
            trajectory["values"].append(float(values[batch_index]))
            trajectory["action_masks"].append(action_masks[batch_index])
            if use_belief:
                trajectory["belief_targets"].append(state["belief_targets"][row_index])

        step_result = env.step(actions)
        # A transition spans all intervening opponent moves, including a
        # possible terminal move after the learner has played its last card.
        for env_index, reward, done in zip(
            step_result["env_indices"], step_result["rewards"], step_result["terminated"],
        ):
            trajectory = trajectories[int(env_index)]
            if trajectory["rewards"]:
                trajectory["rewards"][-1] += float(reward)
                trajectory["dones"][-1] = float(done)

        global_step += len(learner_rows)

        for env_index, episode_return, episode_length in zip(
            step_result["completed_env_indices"],
            step_result["completed_returns"],
            step_result["completed_lengths"],
        ):
            completed_episodes.append(
                {
                    "return": float(episode_return),
                    "length": int(episode_length),
                    "global_step": global_step,
                    "opponent": int(opponent_ids[env_index]),
                }
            )

        state = step_result

    return (
        _trajectories_to_rollout_batch(
            trajectories.values(),
            agent.config.gamma,
            agent.config.gae_lambda,
        ),
        completed_episodes,
        global_step,
    )


def _empty_trajectory(use_belief=False):
    trajectory = {
        "observations": [],
        "actions": [],
        "log_probs": [],
        "rewards": [],
        "dones": [],
        "values": [],
        "action_masks": [],
    }
    if use_belief:
        trajectory["belief_targets"] = []
    return trajectory


def _trajectories_to_rollout_batch(trajectories, gamma, gae_lambda):
    batches = []
    for trajectory in trajectories:
        if not trajectory["rewards"]:
            continue
        advantages, returns = _compute_episode_advantages(
            trajectory["rewards"],
            trajectory["values"],
            gamma,
            gae_lambda,
        )
        batches.append(
            {
                **trajectory,
                "advantages": advantages,
                "returns": returns,
            }
        )

    return RolloutBatch(
        observations=stack_observations(
            observation for batch in batches for observation in batch["observations"]
        ),
        actions=np.asarray(
            [action for batch in batches for action in batch["actions"]],
            dtype=np.int64,
        ),
        log_probs=np.asarray(
            [log_prob for batch in batches for log_prob in batch["log_probs"]],
            dtype=np.float32,
        ),
        rewards=np.asarray(
            [reward for batch in batches for reward in batch["rewards"]],
            dtype=np.float32,
        ),
        dones=np.asarray(
            [done for batch in batches for done in batch["dones"]],
            dtype=np.float32,
        ),
        values=np.asarray(
            [value for batch in batches for value in batch["values"]],
            dtype=np.float32,
        ),
        action_masks=np.asarray(
            [mask for batch in batches for mask in batch["action_masks"]],
            dtype=bool,
        ),
        advantages=np.asarray(
            [advantage for batch in batches for advantage in batch["advantages"]],
            dtype=np.float32,
        ),
        returns=np.asarray(
            [return_ for batch in batches for return_ in batch["returns"]],
            dtype=np.float32,
        ),
        belief_targets=np.asarray(
            [target for batch in batches for target in batch.get("belief_targets", [])],
            dtype=np.int64,
        ) if all("belief_targets" in batch for batch in batches) else None,
    )


def _compute_episode_advantages(rewards, values, gamma, gae_lambda):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    last_advantage = 0.0

    for index in reversed(range(len(rewards))):
        if index == len(rewards) - 1:
            next_value = 0.0
            next_non_terminal = 0.0
        else:
            next_value = values[index + 1]
            next_non_terminal = 1.0

        delta = rewards[index] + gamma * next_value * next_non_terminal - values[index]
        last_advantage = delta + gamma * gae_lambda * next_non_terminal * last_advantage
        advantages[index] = last_advantage

    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def initialize_agent(config, init_model=None, device=None):
    if init_model is None:
        return PPOAgent(config, device=device)
    checkpoint = torch.load(init_model, map_location="cpu", weights_only=True)
    saved = checkpoint["config"]
    if saved["action_dim"] != config.action_dim:
        raise ValueError("Checkpoint action dimension does not match the env.")
    if config.use_belief and not saved.get("use_belief", False):
        raise ValueError("--belief cannot enable belief in an existing checkpoint.")
    architecture_fields = (
        "architecture", "use_belief", "hidden_sizes", "activation", "transformer_dim",
        "transformer_layers", "transformer_heads", "transformer_ff_dim", "transformer_dropout",
    )
    config = replace(config, **{name: saved[name] for name in architecture_fields})
    agent = PPOAgent(config, device=device)
    agent.model.load_state_dict(checkpoint["model_state_dict"])
    return agent


def load_frozen_opponent(path, learner_config, device=None):
    # Reuse weight-only loading for both supervised and PPO checkpoints;
    # the opponent does not need a saved optimizer or the learner's architecture.
    opponent = initialize_agent(replace(learner_config, use_belief=False), path, device)
    opponent.model.requires_grad_(False)
    opponent.model.eval()
    return opponent


def load_opponent_pool(paths, learner_config, device=None):
    # Repeated paths share one loaded model but still raise its sampling weight.
    loaded = {}
    for path in paths:
        if path not in loaded:
            loaded[path] = load_frozen_opponent(path, learner_config, device)
    return [loaded[path] for path in paths]


class OpponentPool:
    """Frozen opponents with stable ids: CLI checkpoints stay, learner snapshots rotate."""

    def __init__(self, paths, learner_config, device=None, max_snapshots=10, latest_prob=0.5):
        self.learner_config = learner_config
        self.device = device
        self.max_snapshots = max_snapshots
        self.latest_prob = latest_prob
        self.history = []
        self.members = []
        for path, opponent in zip(paths, load_opponent_pool(paths, learner_config, device)):
            self._add(path, opponent, snapshot=False, update=0)

    @property
    def agents(self):
        return [member["agent"] for member in self.members]

    @property
    def ids(self):
        return [member["id"] for member in self.members]

    def add_snapshot(self, path, update):
        self._add(path, load_frozen_opponent(path, self.learner_config, self.device), snapshot=True, update=update)
        snapshots = [member for member in self.members if member["snapshot"]]
        if len(snapshots) > self.max_snapshots:
            snapshots[0]["removed_update"] = update
            self.members.remove(snapshots[0])

    def probabilities(self):
        # The newest snapshot gets latest_prob; everything else shares the rest.
        count = len(self.members)
        if count == 1 or not self.members[-1]["snapshot"]:
            return np.full(count, 1.0 / count)
        probabilities = np.full(count, (1.0 - self.latest_prob) / (count - 1))
        probabilities[-1] = self.latest_prob
        return probabilities

    def save(self, path):
        records = [{key: value for key, value in member.items() if key != "agent"} for member in self.history]
        with open(path, "w", encoding="utf-8") as pool_file:
            json.dump(records, pool_file, indent=2)

    def _add(self, path, opponent, snapshot, update):
        member = {
            "id": len(self.history),
            "path": str(path),
            "snapshot": snapshot,
            "added_update": update,
            "removed_update": None,
            "agent": opponent,
        }
        self.history.append(member)
        self.members.append(member)


def _parse_args():
    parser = argparse.ArgumentParser(description="Train masked PPO from scratch with PyTorch.")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000)
    parser.add_argument("--rollout-steps", type=int, default=8192)
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--rollout-size", type=int, default=10000)
    parser.add_argument("--learning-player", type=int, default=0)
    parser.add_argument("--card-play-only", action="store_true", help="Skip bidding and setup; train only card play.")
    parser.add_argument("--fixed-declarer", type=int, choices=[-1, 0, 1, 2], default=None,
                        help="Card-play-only mode: fixed seat, or heuristic selection with -1/default.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env", choices=["python", "cpp"], default="cpp")
    parser.add_argument("--output-dir", default="models")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--continue-model")
    checkpoint.add_argument("--init-model", help="Initialize model weights with fresh PPO hyperparameters/optimizer.")
    parser.add_argument("--opponent-model", nargs="+",
                        help="Frozen checkpoint pool (required for --env cpp). Each game samples one "
                             "to control both other seats; repeat a path to weight it.")
    parser.add_argument("--snapshot-interval", type=int, default=500,
                        help="Add a learner snapshot to the opponent pool every N updates (0 disables).")
    parser.add_argument("--max-snapshots", type=int, default=10,
                        help="Snapshots kept in the pool; the oldest is dropped, --opponent-model entries stay.")
    parser.add_argument("--latest-opponent-prob", type=float, default=0.5,
                        help="Share of games against the newest snapshot; other pool entries split the rest.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--architecture", choices=["mlp", "transformer"], default="transformer")
    parser.add_argument("--belief", dest="use_belief", action="store_true",
                        help="Train an auxiliary supervised hidden-card belief head.")
    parser.set_defaults(use_belief=False)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[512, 512, 512, 512])
    parser.add_argument("--activation", choices=["tanh", "relu", "gelu"], default="gelu")
    parser.add_argument("--transformer-dim", type=int, default=256)
    parser.add_argument("--transformer-layers", type=int, default=4)
    parser.add_argument("--transformer-heads", type=int, default=8)
    parser.add_argument("--transformer-ff-dim", type=int, default=1024)
    parser.add_argument("--transformer-dropout", type=float, default=0.0)
    parser.add_argument("--belief-coef", type=float, default=0.05)
    # None means: use FINE_TUNE_DEFAULTS with --init-model, else SCRATCH_DEFAULTS.
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--update-epochs", type=int, default=None)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--target-kl", type=float, default=None, help="Use 0 to disable KL early stopping.")
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=10)
    return _resolve_hyperparameters(parser.parse_args())


SCRATCH_DEFAULTS = {
    "learning_rate": 3e-4,
    "update_epochs": 4,
    "entropy_coef": 0.01,
    "target_kl": None,
}
# Large updates destroy a pretrained policy: with the scratch defaults, one update
# (KL ~0.1) dropped the mean return from 0.21 to 0.14, while these settings improved it.
FINE_TUNE_DEFAULTS = {
    "learning_rate": 1e-5,
    "update_epochs": 1,
    "entropy_coef": 0.0,
    "target_kl": 0.01,
}


def _resolve_hyperparameters(args):
    defaults = FINE_TUNE_DEFAULTS if args.init_model is not None else SCRATCH_DEFAULTS
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.target_kl is not None and args.target_kl <= 0:
        args.target_kl = None
    return args


def _make_env(args, env_index):
    return SkatSingleAgentEnv(
        learning_player=args.learning_player,
        fixed_declarer=None if args.fixed_declarer == -1 else args.fixed_declarer,
        seed=_env_seed(args.seed, env_index),
        full_game=not args.card_play_only,
    )


def _env_seed(seed, env_index):
    if seed is None:
        return None
    seed_sequence = np.random.SeedSequence([int(seed), int(env_index)])
    return int(seed_sequence.generate_state(1, dtype=np.uint64)[0])


def _save_config(output_dir, args, config):
    payload = {
        "args": vars(args),
        "ppo": {
            **config.__dict__,
            "hidden_sizes": list(config.hidden_sizes),
        },
    }
    with open(output_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(payload, config_file, indent=2)


def _save_episode_history(output_dir, episodes):
    if not episodes:
        return

    fieldnames = ["episode", "global_step", "return", "length"]
    if "opponent" in episodes[0]:
        fieldnames.append("opponent")
    with open(output_dir / "episodes.csv", "w", encoding="utf-8", newline="") as episode_file:
        writer = csv.DictWriter(episode_file, fieldnames=fieldnames)
        writer.writeheader()
        for episode_index, episode in enumerate(episodes, start=1):
            writer.writerow({"episode": episode_index, **episode})


def _mean(values):
    if not values:
        return 0.0
    return float(sum(values) / len(values))


if __name__ == "__main__":
    main()
