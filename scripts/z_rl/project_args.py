"""Stage selection for independent Proof-WF and Proof-MoE runs."""

import math
from pathlib import Path


def add_train_arguments(parser):
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--pretrain_terrain", action="store_true", help="Warm up the heightmap teacher on rough terrain."
    )
    stage.add_argument(
        "--vision_ppo", action="store_true", help="Fine-tune a distilled GRU policy with recurrent PPO."
    )
    parser.add_argument(
        "--retention_coef",
        type=float,
        default=None,
        help="Proof-MoE parkour teacher only. Weight of the frozen warm-up policy on familiar terrain.",
    )


def configure_train(args, env_cfg, agent_cfg):
    from proof_parkour.tasks.locomotion.parkour.config import go2w_parkour as tasks

    if args.task not in tasks.TRAINING_TASKS:
        raise ValueError("Choose a training task from scripts/list_envs.py.")
    if args.device is not None:
        agent_cfg.device = args.device
    teacher = args.task in (tasks.WF_TEACHER, tasks.MOE_TEACHER)
    if args.pretrain_terrain and not teacher:
        raise ValueError("--pretrain_terrain applies only to the heightmap teacher.")
    if args.retention_coef is not None:
        if args.task != tasks.MOE_TEACHER or args.pretrain_terrain or not agent_cfg.resume:
            raise ValueError("--retention_coef requires a resumed Proof-MoE parkour teacher.")
        if not math.isfinite(args.retention_coef) or args.retention_coef < 0:
            raise ValueError("--retention_coef must be finite and nonnegative.")
        agent_cfg.algorithm.retention_loss_coef = args.retention_coef
    if args.task == tasks.MOE_TEACHER:
        agent_cfg.algorithm.pretrain_terrain = args.pretrain_terrain

    if args.teacher_checkpoint:
        if teacher:
            raise ValueError("Use --resume to continue a teacher. --teacher_checkpoint is for students.")
        if not Path(args.teacher_checkpoint).expanduser().is_file():
            raise FileNotFoundError(args.teacher_checkpoint)
    elif not teacher and (not agent_cfg.resume or args.vision_ppo):
        raise ValueError("Pass --teacher_checkpoint with the path to the heightmap PPO checkpoint.")
    if args.vision_ppo:
        if args.task not in (tasks.WF_GRU, tasks.MOE_GRU) or not agent_cfg.resume or args.distributed:
            raise ValueError("--vision_ppo requires a single-device GRU run with --resume.")
        if args.task == tasks.MOE_GRU:
            from proof_parkour.tasks.locomotion.parkour.config.go2w_parkour.moe_agents import (
                configure_moe_vision_ppo,
            )

            configure_moe_vision_ppo(agent_cfg)
        else:
            from proof_parkour.tasks.locomotion.parkour.config.go2w_parkour.agents import configure_vision_ppo

            configure_vision_ppo(agent_cfg)
        env_cfg.enable_vision_ppo()
    env_cfg.use_pretrain_terrain(args.pretrain_terrain)
