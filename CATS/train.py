# SPDX-License-Identifier: Apache-2.0
"""Run CATS V7 from the repository root with python -m CATS.train."""
import argparse
from pathlib import Path


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("mujoco", "isaac"), default="mujoco")
    p.add_argument("--device", default="cpu")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=64, help="Steps per environment in a rollout.")
    p.add_argument("--iterations", type=int, default=1500, help="Total number of updates, including resumed updates.")
    p.add_argument("--stages", type=int, nargs=2, metavar=("EXPERT", "GATE"), default=[600, 300])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--penalty", type=float, default=.5)
    p.add_argument("--motor-budget", type=float, default=8.)
    p.add_argument("--contact-budget", type=float, default=5.)
    p.add_argument("--max-height", type=float, default=.30, help="Upper training step height in metres.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--output", type=Path, default=Path("runs/cats"))
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    if args.num_envs < 8 or args.num_envs % 2:
        p.error("Use an even number of environments, at least eight, for paired teacher/student tasks.")
    if min(args.steps, args.iterations, args.batch_size, args.epochs, args.save_every) < 1:
        p.error("The rollout, optimization and save intervals must be positive.")
    return args


def main():
    args = options()
    import torch

    saved = None
    if args.resume:
        saved = torch.load(args.resume, weights_only=True, map_location=args.device)
        if saved["version"] != 7:
            raise ValueError("Expected a CATS V7 training checkpoint.")
        vars(args).update(saved["config"])
    app = None
    if args.backend == "isaac":
        from .isaac_env import launch, Physics
        app = launch(args.device)
    else:
        from .mujoco_env import Physics

    from .ppo import Trainer
    from .task import Task

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    physics = Physics(args.num_envs, args.device)
    try:
        task = Task(physics, args.num_envs, args.device, args.max_height, saved["curriculum"] if saved else None)
        trainer = Trainer(task, args, saved)
        while trainer.iteration < args.iterations:
            phase, reward = trainer.update()
            i = trainer.iteration
            print(f"iteration={i} phase={phase} mean_reward={reward:.4f}", flush=True)
            if i % args.save_every == 0 or i == args.iterations:
                torch.save(trainer.checkpoint(), args.output / f"model_{i:06d}.pt")
    finally:
        physics.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
