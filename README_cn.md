# Legbot Lab · 运动技能库

[English](README.md) · **简体中文**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3-00695C)](https://github.com/google-deepmind/mujoco)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.3.2-568203?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)

`Loco-skill` 分支按技能组织机器人强化学习代码。每个技能目录都包含训练入口、算法说明和仿真演示。

## [SelfRighting](SelfRighting/README_cn.md) · 轮足机器人跌倒起身

机器人从仰躺或侧倒状态借助腿和车轮翻身，恢复四轮支撑，再制动停稳。训练结合了混合专家模型（MoE）和并行师生学习（CTS）。学生策略根据四帧本体观测为八个专家分配权重，控制十二个腿部关节和四个车轮。

[![轮足机器人从仰躺翻正、四轮着地并停稳的动态预览](SelfRighting/assets/preview.webp)](https://raw.githubusercontent.com/Robot-Nav/Legbot_lab/Loco-skill/SelfRighting/assets/sim2sim.mp4)

**[观看 Sim2Sim 视频 · 9.6 秒 · 720p](https://raw.githubusercontent.com/Robot-Nav/Legbot_lab/Loco-skill/SelfRighting/assets/sim2sim.mp4)**　仰躺、左侧倒、右侧倒

[算法原理](SelfRighting/README_cn.md#策略输入与训练方法) · [安装与训练](SelfRighting/README_cn.md#训练起身策略) · [源码](SelfRighting/) · [参考与许可](SelfRighting/README_cn.md#参考与许可)

公开示例在 Isaac Lab 中直接构建通用机器人，可从零训练。视频用简化外形重绘另一台机器人的 MuJoCo 闭环仿真轨迹。演示模型和策略权重未公开。
