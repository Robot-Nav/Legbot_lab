# SelfRighting · 轮足机器人跌倒起身

[技能目录](../README_cn.md)　|　[English](README.md) · **简体中文**　|　[Sim2Sim 演示](#跌倒起身) · [算法原理](#策略输入与训练方法) · [训练起身策略](#训练起身策略) · [代码结构](#代码结构)

[![Task code: Apache 2.0](https://img.shields.io/badge/Task_code-Apache%202.0-blue.svg)](LICENSE)
[![RSL-RL: BSD-3-Clause](https://img.shields.io/badge/RSL--RL-BSD--3--Clause-4263aa.svg)](RSL_RL_LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3-00695C)](https://github.com/google-deepmind/mujoco)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.3.2-568203?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)

[SelfRighting](train.py) 训练轮足机器人从倒地状态翻正，让车轮重新承重，最后停稳。学生策略根据近四帧的机身运动、关节状态和动作记录控制腿与车轮。[robot.py](robot.py) 直接在 USD 场景中用长方体、胶囊体和圆柱体构建通用仿真机器人，可直接从零训练，无需另行下载 URDF、网格或预训练权重。

## 跌倒起身

[![仰躺起身的 Sim2Sim 动态预览，点击查看完整视频](assets/preview.webp)](https://raw.githubusercontent.com/Robot-Nav/Legbot_lab/Loco-skill/SelfRighting/assets/sim2sim.mp4)

**[观看完整视频 · 9.6 秒 · 720p](https://raw.githubusercontent.com/Robot-Nav/Legbot_lab/Loco-skill/SelfRighting/assets/sim2sim.mp4)**　仰躺、左侧倒、右侧倒

演示策略在 Isaac Lab 中训练，在 MuJoCo 中闭环运行。视频用简化的三维外形重绘仿真轨迹。演示平台与仓库中的通用训练示例不同，演示模型和权重未公开。

### 从翻正到停稳

机身转正时，车轮可能还在空转。四轮落地时，机器人也可能继续向前滑行。起身策略需要处理这两种情况，所以回合会持续到超时，站起后仍然计算奖励。

1. **落地**。环境随机采样侧倒、仰躺或前后翻倒的初始姿态，并随机设置航向。前 0.8 秒让腿部目标跟随实测关节角，轮速目标为零。仰躺样本的比例在前 2,000 次更新中从 15% 逐步升至 45%。
2. **翻正**。策略每 20 毫秒给出一次动作。每条腿对应三个位置目标和一个轮速目标，腿部目标按当前关节角、关节速度上限与机械限位裁剪。车轮可以辅助翻身。
3. **承重和制动**。机身接近站立高度后，四轮承重、腿部回到参考姿态和机身静止会带来额外收益。随着时间推移，轮子空转和反复蹬腿的代价增大。

设 $u$ 为机身向上轴与世界竖直向上的夹角余弦。用 $h$ 表示当前机身高度，用 $h_0$ 表示示例机器人在参考站姿下的机身高度。[奖励函数](task.py) 用下列两项区分翻正与站稳。

```math
O=1-\frac{\arccos(u)}{\pi},\qquad
S=\max(u,0)^2\exp\!\left[-\left(\frac{h-h_0}{0.25h_0}\right)^2\right]
```

倒扣时 $O=0$，侧躺时 $O=0.5$，正立时 $O=1$。即使车身已经转正，趴在地上仍然只能得到很小的 $S$。用 $P$ 表示腿姿匹配度，用 $C$ 表示承重车轮占比，用 $B$ 表示机身静止程度。主奖励为

```math
R_{\mathrm{main}}=2O+S(1+P+C+2PCB).
```

完整奖励还包括制动、四轮静止支撑、关节运动、冲击、动作变化和关节限位。起身奖励和用力代价在落地等待期结束后启用。

### 策略输入与训练方法

| 输入 | 维数 | 内容 |
| --- | ---: | --- |
| `single_obs` | 57 | 机身角速度、投影重力、三维零指令、关节角偏差、关节速度和上一动作。轮角位置清零，轮速保留 |
| `policy` | 228 | 每项观测按时间堆叠四帧，再按项拼接。当前帧直接取自这段历史 |
| `critic` | 109 | 当前无噪声观测加上机身线速度、关节加速度、力矩、车轮接触力历史及峰值、机身高度 |

教师和学生在不同的仿真环境中并行采样，默认按 3∶1 分配。[教师编码器](model.py) 读取仿真状态 $c_t$，学生的[门控网络](moe.py) 根据四帧本体观测 $H_t$ 给出八个专家的权重 $w$。用 $N$ 表示按 $L_2$ 范数归一化。

```math
z_T=N(T(c_t)),\qquad w=\mathrm{softmax}(G(H_t)).
```

学生将八个专家的输出加权求和，再归一化。教师和学生分别把自己的 32 维向量 $z_T$ 或 $z_S$ 与当前帧 $x_t$ 拼接，送入共享动作网络 $D$。网络输出动作分布的均值 $\mu_t$。

```math
z_S=N\left(\sum_{k=1}^{8}w_k E_k(H_t)\right),\qquad
\mu_t=D([z,x_t]).
```

[训练器](ppo.py) 每次更新前采集 24 个控制步，计算广义优势估计 $A$。记 $r$ 为新旧策略对同一动作的概率密度比。裁剪后的比值为 $\hat{r}=\min(1.2,\max(0.8,r))$。PPO 在教师组和学生组内分别求均值，再把两组的策略损失相加。因此，即使教师组的环境更多，两组的策略损失仍然等权。

```math
L_\pi=-\sum_{g\in\{T,S\}}\mathbb{E}_g
\left[\min(rA,\hat{r}A)\right].
```

随后，教师在学生访问过的状态上重新计算目标 $z_T$。蒸馏时将目标视为常量，单独更新学生编码器。均方误差对小批次内的所有样本和 32 个特征维度取平均。第二项约束各专家在这一批样本中的平均权重 $\bar{w}_k$，允许单帧的权重集中在少数专家上。

```math
L_S=\mathrm{MSE}(z_S,z_T)
+\frac{0.01}{8}\sum_{k=1}^{8}\left(\bar{w}_k-\frac{1}{8}\right)^2.
```

执行时，学生策略从四帧历史中提取当前帧，无需教师编码器或价值网络。

## 训练起身策略

从分支根目录运行。使用 Python 3.11、[Isaac Lab 2.3.2](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html) 及配套 Isaac Sim、PyTorch 2.7、NumPy 和 TensorDict。请先按 Isaac Lab 的安装说明配置并激活仿真环境，保留其自带的 PyTorch。起身训练直接使用仓库内的 MoE-CTS 实现，无需安装独立的 RSL-RL 或 MuJoCo。

```bash
git clone --branch Loco-skill --single-branch https://github.com/Robot-Nav/Legbot_lab.git
cd Legbot_lab
python -m pip install "tensordict==0.12.2"
python -m SelfRighting.train --help
```

先用小批量检查场景、策略更新和存档。`--device cpu` 将物理计算与网络更新放在 CPU 上，Isaac Sim 本身仍需满足其运行环境要求。

```bash
python -m SelfRighting.train --device cpu --num-envs 16 \
  --iterations 3 --output SelfRighting/runs/quick
```

继续到第 4 次更新。`--iterations` 指累计更新次数。续训会恢复策略、两个优化器和跌倒姿态课程，重新采样初始状态。

```bash
python -m SelfRighting.train --device cpu --num-envs 16 \
  --resume SelfRighting/runs/quick/model_000003.pt \
  --iterations 4 --output SelfRighting/runs/quick
```

在独立目录开始 GPU 训练。按显存调整并行数，至少需要 4 个环境。下面的命令每隔 300 次更新保存一次检查点，训练结束时再保存一次。可用 `--save-every` 调整间隔。

```bash
python -m SelfRighting.train --device cuda:0 --num-envs 2048 \
  --iterations 12000 --save-every 300 --output SelfRighting/runs/self_righting
```

## 代码结构

| 文件 | 职责 |
| --- | --- |
| [train.py](train.py) · [runner.py](runner.py) | 启动仿真、训练、保存与恢复 |
| [robot.py](robot.py) | 示例机器人的几何结构、关节限位和参考站姿 |
| [env.py](env.py) · [task.py](task.py) | 构建场景，处理动作、观测、跌倒采样与奖励 |
| [model.py](model.py) · [moe.py](moe.py) | 教师编码器、学生专家、共享策略与价值网络 |
| [storage.py](storage.py) · [ppo.py](ppo.py) | 分组采样、优势估计、PPO 与蒸馏 |

## 参考与许可

并行师生训练参考 [CTS](https://arxiv.org/abs/2405.10830)。感谢 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[PyTorch](https://pytorch.org/)、[TensorDict](https://github.com/pytorch/tensordict)、[RSL-RL](https://github.com/leggedrobotics/rsl_rl) 与 [MuJoCo](https://github.com/google-deepmind/mujoco) 社区。任务代码沿用 [Apache 2.0](LICENSE)，由 RSL-RL 改编的训练代码保留 [BSD-3-Clause](RSL_RL_LICENSE) 许可。各文件的许可标识见源码头部。
