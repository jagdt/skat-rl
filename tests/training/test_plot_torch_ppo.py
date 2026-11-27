import pytest

pytest.importorskip("matplotlib")

from skat_rl.training.plot_torch_ppo import update_means  # noqa: E402


def test_update_means_groups_episodes_by_update_boundary():
    episode_steps = [3, 10, 12, 20, 25]
    returns = [1.0, 3.0, 0.0, 4.0, 9.0]

    updates, means = update_means(episode_steps, returns, update_steps=[10, 20, 30, 40])

    assert updates == [1, 2, 3]
    assert means == [2.0, 2.0, 9.0]
