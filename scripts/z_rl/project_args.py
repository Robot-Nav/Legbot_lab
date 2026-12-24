"""Training stages shared by the Go2W teacher and depth students."""

from pathlib import Path


def add_train_arguments(parser):
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--pretrain_terrain", action="store_true", help="Warm up the heightmap teacher on rough terrain."
    )
    stage.add_argument(
        "--vision_ppo", action="store_true", help="Fine-tune a distilled GRU policy with recurrent PPO."
    )


def configure_train(args, env_cfg, agent_cfg):
    if args.device is not None:
        agent_cfg.device = args.device
    teacher = args.task == "ProofPlusPlus-Heightmap-Parkour-PPO-Go2W"
    if args.pretrain_terrain and not teacher:
        raise ValueError("--pretrain_terrain applies only to the heightmap teacher.")
    if args.teacher_checkpoint:
        if teacher:
            raise ValueError("Use --resume to continue a teacher. --teacher_checkpoint is for students.")
        if not Path(args.teacher_checkpoint).expanduser().is_file():
            raise FileNotFoundError(args.teacher_checkpoint)
    elif not teacher and (not agent_cfg.resume or args.vision_ppo):
        raise ValueError("Pass --teacher_checkpoint with the path to the heightmap PPO checkpoint.")
    if args.vision_ppo:
        if args.task != "ProofPlusPlus-Vision-Parkour-GRU-Distill-Go2W" or not agent_cfg.resume or args.distributed:
            raise ValueError("--vision_ppo requires a single-device GRU run with --resume.")
        from proof_parkour.tasks.locomotion.parkour.config.go2w_parkour.agents import configure_vision_ppo

        env_cfg.enable_vision_ppo()
        configure_vision_ppo(agent_cfg)
    env_cfg.use_pretrain_terrain(args.pretrain_terrain)
