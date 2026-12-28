# SPDX-License-Identifier: Apache-2.0
"""Launch the self-righting task. Run from the branch root with python -m SelfRighting.train."""

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="Isaac Lab and PyTorch device")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=12000, help="Total number of updates, including resumed ones")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("SelfRighting/runs"))
    parser.add_argument("--resume", type=Path, help="Local training checkpoint")
    args = parser.parse_args()
    if args.num_envs < 4 or args.iterations < 1 or args.save_every < 1:
        parser.error("Use at least four environments and positive iteration and save counts.")
    if args.resume and not args.resume.is_file():
        parser.error("The resume checkpoint does not exist.")
    args.output = args.output.resolve()
    if args.resume:
        args.resume = args.resume.resolve()
    return args


def main():
    args = parse_args()
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device=args.device)
    try:
        run_training(args)
    finally:
        launcher.app.close()


def run_training(args):
    """Import simulation modules only after Kit has started."""
    from .env import SelfRightingEnv, TrainingBatch, make_cfg
    from .runner import train

    env = SelfRightingEnv(make_cfg(args.num_envs, args.device, args.seed))
    try:
        train(TrainingBatch(env), args.iterations, args.output, args.resume, args.save_every)
    finally:
        env.close()


if __name__ == "__main__":
    main()
