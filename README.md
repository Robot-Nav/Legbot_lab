# Legbot Lab · Locomotion Skills

**English** · [简体中文](README_cn.md)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3-00695C)](https://github.com/google-deepmind/mujoco)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.3.2-568203?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)

The `Loco-skill` branch groups reinforcement learning code by robot skill. Each directory contains a training entry point, an algorithm guide and a simulation demo.

## [SelfRighting](SelfRighting/README.md) · Wheeled quadruped

Starting on its back or either side, the robot rolls upright, transfers its weight to all four wheels and brakes to a stop. The policy combines a mixture of experts (MoE) with concurrent teacher–student training (CTS). The student uses four frames of proprioception to weight eight experts and control twelve leg joints and four wheels.

[![A wheeled quadruped rolls off its back, lands on its wheels and stops](SelfRighting/assets/preview.webp)](https://raw.githubusercontent.com/Robot-Nav/Legbot_lab/Loco-skill/SelfRighting/assets/sim2sim.mp4)

**[Watch the Sim2Sim video · 9.6 s · 720p](https://raw.githubusercontent.com/Robot-Nav/Legbot_lab/Loco-skill/SelfRighting/assets/sim2sim.mp4)**　Back, left side and right side

[Algorithm](SelfRighting/README.md#observations-and-learning) · [Setup and training](SelfRighting/README.md#training) · [Source code](SelfRighting/) · [Credits and licenses](SelfRighting/README.md#credits-and-licenses)

The public example builds a generic robot in Isaac Lab for training from scratch. The video replays a different robot's closed-loop MuJoCo trajectory using simplified geometry. Its model and policy weights are excluded.
