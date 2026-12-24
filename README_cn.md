# DPRL · 深度感知强化学习

[English](README.md) · **简体中文** · [视频演示（哔哩哔哩）](https://www.bilibili.com/video/BV1swSszQEjp/?spm_id_from=333.1387.homepage.video_card.click) · [PROOF 原项目](https://github.com/syw-robotics/proof-loco)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-3.0-527A15?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Go2W](https://img.shields.io/badge/Unitree-Go2W-21262D)](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-1565C0.svg)](LICENSE)

DPRL（Depth Perception Reinforcement Learning）用前视深度图和本体感知训练四轮足机器人的运动策略。平地上，策略需要让轮速跟上机身速度，减少滑移。驶向台阶或沟槽时，策略还要提前改变腿部姿态，为前后轮依次通过障碍留出空间。

本分支以 **Unitree Go2W** 为参考平台，在 [PROOF](https://syw-robotics.github.io/proof-loco/) 的感知回退方法上加入腿轮分组控制、轮载荷估计和循环策略微调。教师能看到仿真高度图，学生只读延迟深度帧和本体历史。画面失效时，学生可以关闭视觉分支，继续依靠本体信息控制腿和轮。

仓库只提供仿真训练代码。Go2W 描述从宇树官方仓库单独获取，训练权重从头生成。

## 视频演示

[在哔哩哔哩观看四轮足机器人深度感知运动演示](https://www.bilibili.com/video/BV1swSszQEjp/?spm_id_from=333.1387.homepage.video_card.click)

演示平台的机械结构、相机和控制配置可能与公开的 Go2W 参考任务不同。

## 训练路线

```mermaid
flowchart LR
    H[高度图预训练] --> T[跑酷教师]
    T --> G[CNN + GRU 学生]
    T --> R[CNN + RSSM 学生]
    G --> P[可选视觉 PPO]
    T -.->|价值网络与动作监督| P
```

| 阶段 | 任务与选项 | 学习内容 |
| --- | --- | --- |
| 教师预训练 | `DPRL-Heightmap-Parkour-PPO-Go2W` 加 `--pretrain_terrain` | 在坡面、台阶和离散障碍上学习速度跟踪、支撑和姿态控制 |
| 教师跑酷 | 同一任务加 `--resume` | 恢复教师权重，在沟槽、高台和连续台阶上继续训练 |
| 视觉蒸馏 | `DPRL-Vision-Parkour-GRU-Distill-Go2W` 或 `DPRL-Vision-Parkour-RSSM-Distill-Go2W` | 从同一个教师分别训练两种时序模型，估计地形特征和深度可靠性 |
| 视觉微调，可选 | GRU 任务加 `--resume --vision_ppo` | 用环境回报修正学生动作，保留教师监督 |

## 安装与模型准备

使用 Linux、Git、Bash 和 [uv](https://docs.astral.sh/uv/)。下列命令针对 Python 3.12 和 Isaac Lab 3.0 系列接口。并行训练建议使用支持 CUDA 的 NVIDIA GPU。先在独立工作目录安装依赖，避免与已有 Isaac Lab 环境混用。

| 依赖 | 用途 |
| --- | --- |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[Newton](https://github.com/newton-physics/newton)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | 并行物理仿真、关节驱动、接触与射线传感器 |
| [LocoLab](https://github.com/syw-robotics/LocoLab)、[Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | 任务注册、地形、指令、观测和训练入口 |
| [Z-RL](https://github.com/syw-robotics/z_rl)、[PyTorch](https://pytorch.org/)、[TensorDict](https://github.com/pytorch/tensordict) | 策略、采样缓存和优化器。默认 Muon 配置需要 PyTorch 2.9 或更高版本 |
| [assetx](https://github.com/syw-robotics/assetx)、[unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description) | 将外部 Go2W 描述和网格转换为本地仿真资产 |

### 1. 安装仿真栈和两个训练包

```bash
mkdir -p ~/dprl-work
cd ~/dprl-work
git clone --branch DPRL --single-branch https://github.com/Robot-Nav/Legbot_lab.git
git clone https://github.com/isaac-sim/IsaacLab.git
git clone https://github.com/syw-robotics/LocoLab.git
git clone https://github.com/syw-robotics/z_rl.git
git -C IsaacLab checkout 5a9126d35450acb1887828b3c12bb92bf5827a0f
git -C LocoLab checkout 6366ab74ff0714dff1211021906dc06a7ade3a6a
git -C z_rl checkout c91193a4136fa17923cfc78b0f53b3f546fee01e

uv venv --python 3.12 .venv
source .venv/bin/activate
bash LocoLab/install.sh "$PWD/IsaacLab" "$PWD/z_rl"
uv pip install -e Legbot_lab/source/proof_parkour -e Legbot_lab/source/z_rl_proof
uv pip install 'mujoco-warp~=3.17.0' 'assetx @ git+https://github.com/syw-robotics/assetx.git@a5672d7273fc39e91674ba26a54d9df7c37f00fd'
```

这里固定了上游源码版本。LocoLab 的安装脚本会使用 Isaac Lab 自带的锁文件，并在当前虚拟环境中安装 Z-RL 和 LocoLab。最后一行指定配套的 MuJoCo Warp 和 assetx 版本。

### 2. 取得公开 Go2W 模型

```bash
cd ~/dprl-work
git clone --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros.git
git -C unitree_ros sparse-checkout set robots/go2w_description
git -C unitree_ros checkout 80b96438bcbc673379b5f35e767c40611f7e0af1
```

每次新开终端，执行下面这组命令。保留 `go2w_description/dae/` 与 `urdf/` 的相对位置。首次构建场景时，assetx 会调用 uv 获取转换工具，并在外部模型目录生成 USD 缓存。该目录需要可写。

```bash
cd ~/dprl-work
source .venv/bin/activate
export GO2W_URDF="$PWD/unitree_ros/robots/go2w_description/urdf/go2w_description.urdf"
test -f "$GO2W_URDF" && test -d "$(dirname "$GO2W_URDF")/../dae"
cd Legbot_lab
python scripts/list_envs.py
```

### 3. 检查一次训练更新

`scripts/list_envs.py` 应列出上表的三个任务。下面的命令用四个 CPU 环境跑一次教师更新，同时检查模型转换、观测、奖励和权重保存。首次运行会编译 Warp 内核。

```bash
python scripts/z_rl/train.py --task DPRL-Heightmap-Parkour-PPO-Go2W \
  --physics newton_mjwarp --device cpu --num_envs 4 --max_iterations 1 \
  --pretrain_terrain --experiment_name go2w_smoke
```

## 开始训练

以下命令从 `Legbot_lab` 根目录在同一个 Bash 会话中执行。示例使用 1024 个并行环境，可按显存调整 `--num_envs`。迭代次数用于说明各阶段如何衔接。

### 1. 先训练高度图教师

```bash
train=(python scripts/z_rl/train.py --physics newton_mjwarp --device cuda:0 --num_envs 1024)
teacher=DPRL-Heightmap-Parkour-PPO-Go2W
gru=DPRL-Vision-Parkour-GRU-Distill-Go2W
rssm=DPRL-Vision-Parkour-RSSM-Distill-Go2W

"${train[@]}" --task "$teacher" --pretrain_terrain --max_iterations 1500
"${train[@]}" --task "$teacher" --resume --max_iterations 8500
```

第二条训练命令取消预训练地形，沿用 `go2w_heightmap` 实验目录。`--max_iterations` 表示本次执行的更新次数。默认恢复最近一次运行。需要指定权重时，加上 `--load_run` 和 `--checkpoint`，分别传入运行子目录名和权重文件名。

### 2. 用跑酷教师蒸馏视觉学生

下例选取最近一次教师运行中编号最高的权重。若有多组实验，请将 `teacher_ckpt` 设为所选跑酷教师的完整文件路径。学生初始化时会复制教师的本体编码器、归一化统计量和动作头。

```bash
teacher_ckpt="$(find "$PWD/logs/z_rl/go2w_heightmap" -type f -name 'model_*.pt' | sort -V | tail -n 1)"
printf '%s\n' "$teacher_ckpt"
"${train[@]}" --task "$gru" --teacher_checkpoint "$teacher_ckpt" --max_iterations 10000
```

也可以从同一教师直接训练 RSSM 学生。它用确定性的后验均值更新记忆，和 GRU 使用相同的地形特征宽度、门控与损失函数。

```bash
"${train[@]}" --task "$rssm" --teacher_checkpoint "$teacher_ckpt" --max_iterations 10000
```

### 3. 用单张 GPU 微调 GRU 学生

```bash
"${train[@]}" --task "$gru" --resume --vision_ppo \
  --teacher_checkpoint "$teacher_ckpt" --max_iterations 500
```

首次微调从 `go2w_vision_gru` 恢复学生，从教师权重读取价值网络。算法按环境分批，按时间顺序重放完整序列，并从采样起点恢复 GRU 隐状态和门状态。后续恢复微调时继续使用 `--vision_ppo`。每次运行的产物保存在 `logs/z_rl/<实验名>/<运行目录>/`，RSSM 使用单独的 `go2w_vision_rssm` 目录。

## 算法与实现

### 腿轮动作与滚动约束

每个策略步输出 16 个动作。前 12 维依次为右前、左前、右后、左后（FR、FL、RR、RL）各腿的髋、大腿、小腿位置偏移。末 4 维按同样顺序驱动车轮。两组动作分别进入带延迟的位置和速度控制器。

```math
q^*=\mathrm{clip}(q_0+s\odot a_{\mathrm{leg}},-10,10)
```

```math
\omega^*=\mathrm{clip}(a_{\mathrm{wheel}}/r,-\omega_{\max},\omega_{\max})
```

$s$ 对髋关节取 0.125，其余腿关节取 0.25。$r$ 为参考轮半径，$\omega_{\max}$ 从外部模型读取。单位轮动作对应 1 m/s 的轮缘线速度。左右镜像时交换同轴两侧，只有髋关节反号。轮角度会持续累积，因此本体观测使用轮速。

[滚动奖励](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/rewards.py) 用轮心线速度和角速度近似接触点速度 $v_c=v+\omega\times(0,0,-r)$。平地上约束水平滑移、轮子离地和前后载荷偏差。轮下或前方高差增大时，约束权重下降，策略可以抬轮越障。课程按地形切换指令，在直行障碍区根据前进距离和横向偏移调整难度。

### 高度图教师

物理仿真频率为 200 Hz，控制频率为 50 Hz。每帧本体观测含角速度、重力投影、速度指令、腿关节位置、全部关节速度和上一动作，共 53 维。$p_t$ 表示归一化后的 10 帧历史，$x_t$ 是其中最新一帧，$H_t$ 是 $9\times18$ 高度图。

```math
u_t=E_p(p_t),\qquad z_t=m_t\tanh(E_h(H_t))
```

```math
\bar{a}_t^T=f_T([u_t,x_t,z_t])
```

教师在指定地形上以 0.4 的概率整回合关闭地形特征，即 $m_t=0$。掩码乘在编码之后，可以把整个地形特征置零。动作头接收 $32+53+32=117$ 维输入。价值网络始终读取完整高度图和 88 维特权观测。

[教师 PPO](source/z_rl_proof/proof_rl/algorithms/wheeled.py) 使用广义优势估计（$\gamma=0.99$，$\lambda=0.95$）。策略项最大化以下裁剪目标。

```math
\rho_t=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\mathrm{old}}(a_t\mid o_t)}
```

```math
J_{\mathrm{clip}}=\mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\mathrm{clip}(\rho_t,0.8,1.2)\hat{A}_t\right)\right]
```

本体特征的前 3 维估计机身线速度，接下来的 4 维估计各轮支撑载荷。直行且左右地形接近时，附加损失鼓励两侧腿协调运动，轮速仍可差速。熵项按 $H_{\mathrm{leg}}+0.5H_{\mathrm{wheel}}$ 计算。

### 深度学生与感知回退

[虚拟相机](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/camera.py) 以 20 Hz 生成 $48\times27$ 的深度图。裁边、模糊、归一化和噪声处理后，学生从历史缓冲区读取两帧，相隔两个相机周期，额外延迟为零或一帧。输入形状为 `[N, 2, 23, 44]`。

训练时，`depth_corrupt` 与选中的最新帧对齐，**1 表示有效，0 表示失效**。它为教师和损失函数提供标签，学生只能从深度图与本体历史判断画面是否可信。

CNN 与 GRU 或 RSSM 预测地形特征 $\mu_t$。方差头预测对数方差 $\ell_t$，取值限制在 $[-8,5]$。门控网络结合本体特征、对数方差和地形估计，得到深度有效概率 $q_t$。门初始关闭，分数达到 0.8 时打开，低于 0.5 时关闭。两者之间保持上一步状态。

```math
\tau_t=0.8-0.3g_{t-1},\qquad g_t=\mathbf{1}[q_t\ge\tau_t]
```

```math
a_t^S=f_S([u_t,x_t,g_t\mu_t])
```

例如，分数依次为 0.85、0.62、0.43、0.65 时，门依次为开、开、关、关。关门只屏蔽进入动作头的地形特征，时序模型仍在更新。

### 蒸馏目标

教师用深度有效标记作为 $m_t$，因此画面失效时，学生得到的是关闭地形分支后的教师动作和零地形目标。腿与轮分别计算动作均方误差，再按组平均，避免 12 个腿关节压低 4 个轮速目标的相对权重。

```math
L_{\mathrm{act}}=\frac{\mathrm{MSE}_{\mathrm{leg}}+\mathrm{MSE}_{\mathrm{wheel}}}{2}
```

```math
L_{\mathrm{var}}=\frac{1}{2}\left\langle(z_t-\mathrm{sg}(\mu_t))^2 e^{-\ell_t}+\ell_t\right\rangle
```

$\mathrm{sg}$ 表示停止梯度，尖括号表示对样本和特征取平均。重构损失合并地形特征误差、方差损失和门控的二元交叉熵。

```math
L_{\mathrm{recon}}=2\,\mathrm{MSE}(\mu_t,z_t)+L_{\mathrm{var}}+\mathrm{BCE}(q_t,m_t)
```

记 $k$ 为已完成的蒸馏更新次数。总损失为

```math
L_{\mathrm{distill}}=L_{\mathrm{recon}}+2\,\mathbf{1}[k\ge 500]\,L_{\mathrm{act}}
```

前 500 次更新由教师控制机器人，学生学习地形特征、方差与门控。随后学生接管动作，动作头解冻，教师继续在学生访问的状态上提供监督。本体编码器和归一化统计量在蒸馏阶段保持冻结。

### 蒸馏后的循环 PPO

[视觉 PPO](source/z_rl_proof/proof_rl/algorithms/vision_ppo.py) 在 GRU 的动作均值上加入探索噪声，用学生自己采集的轨迹更新策略。价值网络单独拟合回报。动作模仿项约束学生与教师的差异，其余辅助项维持地形、速度和支撑载荷估计。

```math
L_{\mathrm{aux}}=0.1L_{\mathrm{vel}}+0.1L_{\mathrm{load}}+0.05L_{\mathrm{pair}}
```

```math
L_{\mathrm{vision}}=-J_{\mathrm{clip}}+L_{\mathrm{act}}+0.05L_{\mathrm{recon}}+L_{\mathrm{aux}}
```

辅助损失 $L_{\mathrm{aux}}$ 包含速度估计、轮载荷估计和左右腿协调三项。$L_{\mathrm{recon}}$ 沿用蒸馏阶段的重构损失。此阶段允许本体编码器继续学习，归一化统计量保持不变。

## 代码导航与排查

| 位置 | 修改内容 |
| --- | --- |
| [训练入口](scripts/z_rl/project_args.py) · [任务注册](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/__init__.py) | 阶段选项、任务 ID 和训练器映射 |
| [Go2W 接口](source/proof_parkour/proof_parkour/assets/go2w.py) · [动作](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/actions.py) · [观测](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/observations.py) | 关节、轴向、动作缩放和历史顺序 |
| [训练场景](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/scene.py) · [地形](source/proof_parkour/proof_parkour/utils/terrains/terrains_cfg.py) · [事件](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/events.py) | 地形生成、接触检测、动力学随机化和相机干扰 |
| [训练参数](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/agents.py) · [模型](source/z_rl_proof/proof_rl/models/) · [算法](source/z_rl_proof/proof_rl/algorithms/) | 教师、时序模型、蒸馏权重和视觉 PPO |

- **任务列表为空**时，检查当前 Python 环境和两个本地包的安装位置。模型在构建环境时才会加载。
- **模型加载失败**时，检查 `GO2W_URDF`、相邻网格目录和仓库版本。普通 Go2 的足端关节无法提供四个轮速动作。
- **显存不足**时，先减少并行环境数，再调小 `agents.py` 中的 `image_batch_size`。深度观测缓存默认放在主机内存中。
- **恢复权重时报尺寸错误**时，核对任务、动作顺序、深度分辨率和记忆类型。GRU 与 RSSM 的循环状态结构不同。

## 致谢与许可

感谢 Siyuan Wang、Dongjie Zhu、Jinxuan Lu、Wenjun Xu 和 Jiankun Wang 在 [PROOF 论文](https://arxiv.org/abs/2611.18305)与[开源实现](https://github.com/syw-robotics/proof-loco)中提出的感知回退方法。DPRL 沿用其高度图掩码教师、视觉蒸馏与感知失效回退设计。

> [PROOF: Perceptive Robustness via Out-of-Distribution Fallback for Legged Locomotion](https://syw-robotics.github.io/proof-loco/)

感谢 Isaac Lab、LocoLab、Z-RL、[rsl_rl](https://github.com/leggedrobotics/rsl_rl)、assetx 和宇树科技。相机观测与虚拟障碍的实现还参考了 [InstinctLab](https://github.com/project-instinct/InstinctLab)。

训练代码采用 [BSD-3-Clause](LICENSE) 许可，保留上游版权声明。外部依赖与机器人模型遵循各自的许可。
