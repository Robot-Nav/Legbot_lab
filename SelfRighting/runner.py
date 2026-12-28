# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-device training and local checkpoints."""

from pathlib import Path

import torch

from .ppo import MoECTS


def _save(algo: MoECTS, output: Path, completed: int, step_count: int):
    checkpoint = output / f"model_{completed:06d}.pt"
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state_dict": algo.policy.state_dict(),
            "optimizer_state_dict": algo.optimizer.state_dict(),
            "optimizer_stu_enc_state_dict": algo.optimizer_stu_enc.state_dict(),
            "iter": completed - 1,
            "next_iter": completed,
            "env_common_step_counter": step_count,
            "infos": None,
        },
        temporary,
    )
    temporary.replace(checkpoint)


def train(env, iterations: int, output: Path, resume: Path | None, save_every: int):
    """Train until the absolute target number of updates has been completed."""
    if iterations < 1 or save_every < 1:
        raise ValueError("iterations and save_every must be positive.")
    output.mkdir(parents=True, exist_ok=True)
    base_env = env.unwrapped
    start = 0
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        start = int(state["next_iter"] if "next_iter" in state else state["iter"] + 1)
        if start >= iterations:
            raise ValueError(f"Checkpoint already contains {start} updates. Increase --iterations.")
        # Reset samples new poses at the restored curriculum stage.
        base_env.common_step_counter = int(state["env_common_step_counter"])

    obs, _ = env.reset()
    algo = MoECTS(obs, env.num_actions)
    if resume is not None:
        algo.policy.load_state_dict(state["model_state_dict"])
        algo.optimizer.load_state_dict(state["optimizer_state_dict"])
        algo.optimizer_stu_enc.load_state_dict(state["optimizer_stu_enc_state_dict"])
        del state

    # Stagger timeouts. The task tracks elapsed settling time independently.
    base_env.episode_length_buf.random_(int(base_env.max_episode_length))
    for completed in range(start + 1, iterations + 1):
        obs = algo.rollout(env, obs)
        policy, value, latent = algo.update()
        print(
            f"Update {completed}/{iterations}  policy={policy:.5f}  value={value:.5f}  latent={latent:.5f}",
            flush=True,
        )
        if completed % save_every == 0 or completed == iterations:
            _save(algo, output, completed, int(base_env.common_step_counter))
