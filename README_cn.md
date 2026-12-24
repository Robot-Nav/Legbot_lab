# Proof-WF & Proof-MoE · Perceptive Robustness via Out-of-Distribution Fallback for Wheeled Quadruped Locomotion

[English](README.md) · **简体中文** · [视频演示（哔哩哔哩）](https://www.bilibili.com/video/BV1swSszQEjp/?spm_id_from=333.1387.homepage.video_card.click) · [PROOF 原项目](https://github.com/syw-robotics/proof-loco)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-3.0-527A15?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Latent MoE](https://img.shields.io/badge/Latent_MoE-4_experts-0F766E)](source/z_rl_proof/proof_rl/models/latent_moe.py)
[![Go2W](https://img.shields.io/badge/Unitree-Go2W-21262D)](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-1565C0.svg)](LICENSE)

Proof-WF 和 Proof-MoE 用深度感知强化学习训练四轮足机器人的越障策略，公开示例使用宇树 **Go2W**。两套框架沿用 [PROOF](https://syw-robotics.github.io/proof-loco/) 的感知回退机制。教师看仿真高度图，学生用两帧深度图和本体历史控制 12 个腿关节和 4 个轮子。深度失效时，学生靠本体感知继续运动。

| 框架 | 策略网络 | 价值网络 | 视觉学生 |
| --- | --- | --- | --- |
| [Proof-WF](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/agents.py) | 共享 MLP，直接输出腿轮动作 | 单价值头 | GRU 或 RSSM |
| [Proof-MoE](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/moe_agents.py) | 共享运动特征叠加 4 个专家的隐状态残差 | 按地形选择 4 个价值头之一 | GRU 或 RSSM |

Proof-MoE 针对多地形联合训练中的技能退化。比如从坡地转到沟槽和高台训练后，仍用预训练策略约束机器人在坡地上的动作。

[四轮足机器人运动演示（B 站）](https://www.bilibili.com/video/BV1swSszQEjp/?spm_id_from=333.1387.homepage.video_card.click)

```mermaid
flowchart LR
    W[Proof-WF] --> WT[高度图教师]
    WT --> WG[GRU 蒸馏]
    WT --> WR[RSSM 蒸馏]
    WG --> WP[视觉 PPO]
    WR --> WP
    M[Proof-MoE] --> MT[多专家高度图教师]
    MT --> MG[多专家 GRU 蒸馏]
    MT --> MR[多专家 RSSM 蒸馏]
    MG --> MP[多专家视觉 PPO]
    MR --> MP
```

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
mkdir -p ~/proof-work
cd ~/proof-work
git clone --branch Proof-MoE --single-branch https://github.com/Robot-Nav/Legbot_lab.git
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
cd ~/proof-work
git clone --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros.git
git -C unitree_ros sparse-checkout set robots/go2w_description
git -C unitree_ros checkout 80b96438bcbc673379b5f35e767c40611f7e0af1
```

每次新开终端，执行下面这组命令。保留 `go2w_description/dae/` 与 `urdf/` 的相对位置。首次构建场景时，assetx 会调用 uv 获取转换工具，并在外部模型目录生成 USD 缓存。该目录需要可写。

```bash
cd ~/proof-work
source .venv/bin/activate
export GO2W_URDF="$PWD/unitree_ros/robots/go2w_description/urdf/go2w_description.urdf"
test -f "$GO2W_URDF" && test -d "$(dirname "$GO2W_URDF")/../dae"
cd Legbot_lab
python scripts/list_envs.py
```

### 3. 检查训练环境

`scripts/list_envs.py` 应列出 6 个任务。以下命令分别在 CPU 上跑一次教师更新，检查模型加载、采样和保存。首次运行会编译 Warp 内核。

```bash
for family in Proof-WF Proof-MoE; do
  python scripts/z_rl/train.py --task "${family}-Heightmap-Parkour-PPO-Go2W" \
    --physics newton_mjwarp --device cpu --num_envs 4 --max_iterations 1 \
    --pretrain_terrain --experiment_name "${family}_smoke"
done
```

## 训练

以下命令在 `Legbot_lab` 根目录执行。先设置训练参数，再选择一套框架。示例使用 700 个并行环境，显存不足时调小 `--num_envs`。`--max_iterations` 表示本次运行的更新次数。

两套框架共用仿真环境和动作定义，分别写入 `logs/z_rl/proof_wf_go2w_*` 和 `logs/z_rl/proof_moe_go2w_*`。加载权重时会检查框架标记，避免混用。

```bash
train=(python scripts/z_rl/train.py --physics newton_mjwarp --device cuda:0 --num_envs 700)
latest_teacher() {
  find "$PWD/logs/z_rl/$1" -type f -name 'model_*.pt' | sort -V | tail -n 1
}
```

`--pretrain_terrain` 先在坡面、普通楼梯和离散障碍上训练。去掉该选项并加 `--resume` 后，教师继续学习沟槽、高台等地形。默认恢复最近的运行，也可用 `--load_run` 和 `--checkpoint` 指定运行目录名与权重文件名。多组实验并行时，请手动指定对应的跑酷教师权重。

两套框架都可以从各自的跑酷教师直接蒸馏 GRU 或 RSSM。每个学生单独保存权重，切换记忆模型时从同一教师重新蒸馏。

### Proof-WF

```bash
wf_teacher=Proof-WF-Heightmap-Parkour-PPO-Go2W
"${train[@]}" --task "$wf_teacher" --pretrain_terrain --max_iterations 1500
"${train[@]}" --task "$wf_teacher" --resume --max_iterations 8500
wf_ckpt="$(latest_teacher proof_wf_go2w_heightmap)"
```

下例蒸馏 GRU。训练 RSSM 时，把 `wf_student` 设为 `$wf_rssm`。

```bash
wf_gru=Proof-WF-Vision-Parkour-GRU-Distill-Go2W
wf_rssm=Proof-WF-Vision-Parkour-RSSM-Distill-Go2W
wf_student="$wf_gru"
"${train[@]}" --task "$wf_student" --teacher_checkpoint "$wf_ckpt" --max_iterations 10000
```

可选的视觉 PPO 微调使用单张 GPU。

```bash
"${train[@]}" --task "$wf_student" --resume --vision_ppo \
  --teacher_checkpoint "$wf_ckpt" --max_iterations 500
```

### Proof-MoE

从预训练切换到跑酷时，教师会冻结一份预训练策略。`--retention_coef` 控制旧地形上的动作保持损失，默认值为 0.1。设为 0 即可做对照实验。

```bash
moe_teacher=Proof-MoE-Heightmap-Parkour-PPO-Go2W
"${train[@]}" --task "$moe_teacher" --pretrain_terrain --max_iterations 1500
"${train[@]}" --task "$moe_teacher" --resume --retention_coef 0.1 --max_iterations 8500
moe_ckpt="$(latest_teacher proof_moe_go2w_heightmap)"
```

下例蒸馏 RSSM。训练 GRU 时，把 `moe_student` 设为 `$moe_gru`。

```bash
moe_gru=Proof-MoE-Vision-Parkour-GRU-Distill-Go2W
moe_rssm=Proof-MoE-Vision-Parkour-RSSM-Distill-Go2W
moe_student="$moe_rssm"
"${train[@]}" --task "$moe_student" --teacher_checkpoint "$moe_ckpt" --max_iterations 10000
```

可选的视觉 PPO 微调使用单张 GPU。

```bash
"${train[@]}" --task "$moe_student" --resume --vision_ppo \
  --teacher_checkpoint "$moe_ckpt" --max_iterations 500
```

首次微调从对应的 `*_vision_gru` 或 `*_vision_rssm` 目录恢复学生，从教师权重初始化价值网络。继续微调时保留 `--vision_ppo`，程序会恢复价值网络与优化器。

## 算法与实现

### Proof-MoE 的隐状态融合

[多专家动作头](source/z_rl_proof/proof_rl/models/latent_moe.py) 接在感知门之后。记 $u_t$ 为本体历史编码，$x_t$ 为最新一帧本体观测，$b_t$ 为教师的掩码 $m_t$ 或学生的门状态 $g_t$，$v_t$ 为门控前的地形特征。共享网络和路由器读取同一组 117 维特征。额外的门状态只控制专家残差，能区分地形特征恰好为零和视觉失效两种情况。

```math
X_t=[u_t,x_t,b_t v_t],\qquad w_t=\mathrm{softmax}(R(X_t))
```

```math
h_t=F(X_t)+b_t\sum_{i=1}^{4}w_{t,i}E_i(X_t),\qquad a_t=D(h_t)
```

共享网络的层宽为 `512 → 256 → 128`。每个专家用一个 64 维隐藏层生成 128 维残差，四个专家全部参与计算。加权融合后，由同一个解码器输出 16 维动作。门关闭时，地形输入和专家残差同时归零，GRU 或 RSSM 仍更新记忆。蒸馏初始化会复制教师的共享网络、路由器、专家和解码器。

### 地形价值头与旧技能保持

[地形分组](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/moe_env.py) 将坡地、普通楼梯与离散障碍、直线楼梯与越障、沟槽分为四组。[价值网络](source/z_rl_proof/proof_rl/models/terrain_critic.py) 共享高度图和特权观测编码器，用地形编号选择一个标量价值。编号只用于训练时的价值估计与旧技能保持，策略推理无需地形标签。

[路由均衡损失](source/z_rl_proof/proof_rl/algorithms/latent_moe.py) 只统计门打开的样本。$\bar w_i$ 为这些样本分给第 $i$ 个专家的平均权重。整批门都关闭时，此项取零。

```math
L_{\mathrm{bal}}=4\sum_{i=1}^{4}(\bar w_i-1/4)^2
```

从预训练权重恢复跑酷训练时，教师会保留一份冻结的策略和归一化统计量。在坡地、普通楼梯和离散障碍上，新旧策略读取相同的观测和掩码，按腿和轮分别计算动作均方误差。后续恢复训练沿用最初的参考策略。

```math
L_{\mathrm{keep}}=\mathbb{E}_{s\in B_{\mathrm{old}}}\left[L_{\mathrm{act}}(a_s,a_s^{\mathrm{ref}})\right]
```

```math
L_{\mathrm{teacher}}=L_{\mathrm{WF}}+10^{-4}L_{\mathrm{bal}}+\lambda L_{\mathrm{keep}}
```

$L_{\mathrm{WF}}$ 是下文的教师 PPO 与辅助损失。$\lambda$ 默认取 0.1。没有预训练参考策略或当前批次没有旧地形时，保持项为零。动作蒸馏和视觉 PPO 也加入系数为 $10^{-4}$ 的路由均衡损失。

训练时可同时查看 `route_active` 和 `expert_0_usage` 到 `expert_3_usage`。前者记录教师门打开的比例，后者记录有效样本的路由权重。比较两套框架时，用同一组地形和随机种子，分别检查旧地形、训练中未见过的地形和深度遮挡场景。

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

教师在指定地形上以 0.4 的概率整回合关闭地形特征，即 $m_t=0$。掩码乘在编码之后，可以把整个地形特征置零。Proof-WF 动作头接收 $32+53+32=117$ 维输入。价值网络始终读取完整高度图和 88 维特权观测。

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

例如，分数依次为 0.85、0.62、0.43、0.65 时，门依次为开、开、关、关。门关闭时，时序模型仍在更新。

### RSSM 状态更新

[RSSM 记忆模块](source/z_rl_proof/proof_rl/modules/rssm_memory.py) 保留 128 维确定性状态 $d_t$ 和 32 维后验均值 $s_t$。先用上一步状态推进记忆，再结合本体特征 $u_t$ 和深度图编码 $c_t$ 更新后验。训练和推理均使用后验均值。

```math
d_t=T(d_{t-1},s_{t-1}),\qquad s_t=P(d_t,u_t,c_t)
```

```math
\mu_t=\tanh(H([d_t,s_t]))
```

输出的 32 维地形特征与 GRU 接口一致。Proof-MoE 的感知门使用该特征控制四个专家的残差。视觉 PPO 按环境回放时，同时恢复两组状态与门状态。单个环境结束时，只清空该环境的记忆。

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

记 $k$ 为已完成的蒸馏更新次数。Proof-WF 的蒸馏损失为

```math
L_{\mathrm{distill}}=L_{\mathrm{recon}}+2\,\mathbf{1}[k\ge 500]\,L_{\mathrm{act}}
```

前 500 次更新由教师控制机器人，学生学习地形特征、方差与门控。随后学生接管动作，动作头解冻，教师继续在学生访问的状态上提供监督。本体编码器和归一化统计量在蒸馏阶段保持冻结。

### 蒸馏后的循环 PPO

[视觉 PPO](source/z_rl_proof/proof_rl/algorithms/vision_ppo.py) 在学生策略的动作均值上加入探索噪声，用学生自己采集的轨迹更新策略。价值网络单独拟合回报。动作模仿项约束学生与教师的差异，其余辅助项维持地形、速度和支撑载荷估计。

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

感谢 Siyuan Wang、Dongjie Zhu、Jinxuan Lu、Wenjun Xu 和 Jiankun Wang 开源 [PROOF](https://github.com/syw-robotics/proof-loco)。两套框架沿用了[论文](https://arxiv.org/abs/2611.18305)中的高度图掩码、视觉蒸馏与感知回退方法。

感谢 Isaac Lab、LocoLab、Z-RL、[rsl_rl](https://github.com/leggedrobotics/rsl_rl)、assetx 和宇树科技。相机观测与虚拟障碍的实现还参考了 [InstinctLab](https://github.com/project-instinct/InstinctLab)。

训练代码采用 [BSD-3-Clause](LICENSE) 许可，保留上游版权声明。外部依赖与机器人模型遵循各自的许可。
