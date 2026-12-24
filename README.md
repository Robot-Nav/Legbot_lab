# Proof-WF & Proof-MoE · Perceptive Robustness via Out-of-Distribution Fallback for Wheeled Quadruped Locomotion

**English** · [简体中文](README_cn.md) · [Video demo on Bilibili](https://www.bilibili.com/video/BV1swSszQEjp/?spm_id_from=333.1387.homepage.video_card.click) · [Upstream PROOF](https://github.com/syw-robotics/proof-loco)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-3.0-527A15?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Latent MoE](https://img.shields.io/badge/Latent_MoE-4_experts-0F766E)](source/z_rl_proof/proof_rl/models/latent_moe.py)
[![Go2W](https://img.shields.io/badge/Unitree-Go2W-21262D)](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-1565C0.svg)](LICENSE)

Both frameworks use the **Unitree Go2W** as a reference wheeled quadruped and build on [PROOF](https://syw-robotics.github.io/proof-loco/). A teacher learns from simulated heightmaps. Its student uses two depth frames and proprioceptive history to command 12 leg joints and four wheels. When depth fails, the student falls back to proprioception.

| Framework | Actor | Critic | Depth student |
| --- | --- | --- | --- |
| [Proof-WF](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/agents.py) | One MLP for leg and wheel commands | Single value head | GRU or RSSM |
| [Proof-MoE](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/moe_agents.py) | Shared motion features with four latent residual experts | Four terrain-specific value heads | GRU or RSSM |

Proof-MoE targets skill loss during mixed-terrain training. For example, while the teacher learns gaps and ledges, a frozen warm-up policy still supervises its actions on slopes.

[Watch the wheeled quadruped demo on Bilibili](https://www.bilibili.com/video/BV1swSszQEjp/?spm_id_from=333.1387.homepage.video_card.click)

```mermaid
flowchart LR
    W[Proof-WF] --> WT[Heightmap teacher]
    WT --> WG[GRU distillation]
    WT --> WR[RSSM distillation]
    WG --> WP[Vision PPO]
    WR --> WP
    M[Proof-MoE] --> MT[MoE heightmap teacher]
    MT --> MG[MoE GRU distillation]
    MT --> MR[MoE RSSM distillation]
    MG --> MP[MoE vision PPO]
    MR --> MP
```

## Installation and robot model

Use Linux, Git, Bash and [uv](https://docs.astral.sh/uv/). The commands below target Python 3.12 and the Isaac Lab 3.0 APIs. For parallel training, use a CUDA-capable NVIDIA GPU. Start in a separate workspace to keep this stack isolated from other Isaac Lab installations.

| Dependency | Role |
| --- | --- |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Newton](https://github.com/newton-physics/newton), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | Parallel physics, joint drives, contact sensors and ray casting |
| [LocoLab](https://github.com/syw-robotics/LocoLab), [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Task registration, terrain, commands, observations and training entry point |
| [Z-RL](https://github.com/syw-robotics/z_rl), [PyTorch](https://pytorch.org/), [TensorDict](https://github.com/pytorch/tensordict) | Policies, rollout storage and optimizers. The default Muon configuration requires PyTorch 2.9 or newer |
| [assetx](https://github.com/syw-robotics/assetx), [unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description) | Convert the external Go2W description and meshes into local simulation assets |

### 1. Install the simulator and both training packages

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

The commands select specific upstream source revisions. LocoLab's installer uses the Isaac Lab lockfile and installs Z-RL and LocoLab into the active environment. The final command selects the corresponding MuJoCo Warp and assetx versions.

### 2. Fetch the public Go2W model

```bash
cd ~/proof-work
git clone --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros.git
git -C unitree_ros sparse-checkout set robots/go2w_description
git -C unitree_ros checkout 80b96438bcbc673379b5f35e767c40611f7e0af1
```

Run the following block in each new shell. Keep `go2w_description/dae/` beside `urdf/`. On first scene creation, assetx invokes uv to fetch conversion tools and caches USD files alongside the external model. The directory must be writable.

```bash
cd ~/proof-work
source .venv/bin/activate
export GO2W_URDF="$PWD/unitree_ros/robots/go2w_description/urdf/go2w_description.urdf"
test -f "$GO2W_URDF" && test -d "$(dirname "$GO2W_URDF")/../dae"
cd Legbot_lab
python scripts/list_envs.py
```

### 3. Check the training environment

`scripts/list_envs.py` should list six tasks. These CPU checks run one teacher update per framework, including model loading, sampling and saving. Warp compiles kernels on first use.

```bash
for family in Proof-WF Proof-MoE; do
  python scripts/z_rl/train.py --task "${family}-Heightmap-Parkour-PPO-Go2W" \
    --physics newton_mjwarp --device cpu --num_envs 4 --max_iterations 1 \
    --pretrain_terrain --experiment_name "${family}_smoke"
done
```

## Train

Run these commands from the `Legbot_lab` root in one Bash session. Set up the trainer, then pick a framework. The examples use 700 environments. Reduce `--num_envs` to fit available memory. `--max_iterations` counts updates in the current run.

The frameworks share the simulator and action layout. Proof-WF writes to `logs/z_rl/proof_wf_go2w_*` and Proof-MoE to `logs/z_rl/proof_moe_go2w_*`. The loader checks the framework tag before restoring any weights.

```bash
train=(python scripts/z_rl/train.py --physics newton_mjwarp --device cuda:0 --num_envs 700)
latest_teacher() {
  find "$PWD/logs/z_rl/$1" -type f -name 'model_*.pt' | sort -V | tail -n 1
}
```

Start on slopes, ordinary stairs and discrete obstacles with `--pretrain_terrain`. Replace it with `--resume` for mixed parkour terrain including gaps and ledges. The runner resumes the latest run by default. Use `--load_run` and `--checkpoint` to select a run directory and file. When training several experiments, set the teacher path explicitly.

Each framework can distill either a GRU or an RSSM from its own parkour teacher. The students use separate checkpoints. To switch memory models, start a new distillation from the same teacher.

### Proof-WF

```bash
wf_teacher=Proof-WF-Heightmap-Parkour-PPO-Go2W
"${train[@]}" --task "$wf_teacher" --pretrain_terrain --max_iterations 1500
"${train[@]}" --task "$wf_teacher" --resume --max_iterations 8500
wf_ckpt="$(latest_teacher proof_wf_go2w_heightmap)"
```

This example distills a GRU student. For RSSM, set `wf_student` to `$wf_rssm`.

```bash
wf_gru=Proof-WF-Vision-Parkour-GRU-Distill-Go2W
wf_rssm=Proof-WF-Vision-Parkour-RSSM-Distill-Go2W
wf_student="$wf_gru"
"${train[@]}" --task "$wf_student" --teacher_checkpoint "$wf_ckpt" --max_iterations 10000
```

Optional vision PPO fine-tuning runs on a single GPU.

```bash
"${train[@]}" --task "$wf_student" --resume --vision_ppo \
  --teacher_checkpoint "$wf_ckpt" --max_iterations 500
```

### Proof-MoE

Switching from warm-up to parkour freezes a copy of the warm-up actor. `--retention_coef` weights the action retention loss on familiar terrain. It defaults to 0.1 and can be set to zero for an ablation.

```bash
moe_teacher=Proof-MoE-Heightmap-Parkour-PPO-Go2W
"${train[@]}" --task "$moe_teacher" --pretrain_terrain --max_iterations 1500
"${train[@]}" --task "$moe_teacher" --resume --retention_coef 0.1 --max_iterations 8500
moe_ckpt="$(latest_teacher proof_moe_go2w_heightmap)"
```

This example distills an RSSM student. For GRU, set `moe_student` to `$moe_gru`.

```bash
moe_gru=Proof-MoE-Vision-Parkour-GRU-Distill-Go2W
moe_rssm=Proof-MoE-Vision-Parkour-RSSM-Distill-Go2W
moe_student="$moe_rssm"
"${train[@]}" --task "$moe_student" --teacher_checkpoint "$moe_ckpt" --max_iterations 10000
```

Optional vision PPO fine-tuning runs on a single GPU.

```bash
"${train[@]}" --task "$moe_student" --resume --vision_ppo \
  --teacher_checkpoint "$moe_ckpt" --max_iterations 500
```

The first fine-tuning run restores the student from the corresponding `*_vision_gru` or `*_vision_rssm` directory and initializes the critic from the teacher. Keep `--vision_ppo` on subsequent resumes to restore the fine-tuned critic and optimizer.

## Method

### Latent fusion in Proof-MoE

The [MoE action head](source/z_rl_proof/proof_rl/models/latent_moe.py) follows the perception gate. Let $u_t$ encode proprioceptive history, $x_t$ be the latest proprioceptive frame, $b_t$ denote the teacher mask $m_t$ or the student gate $g_t$, and let $v_t$ denote the terrain feature before masking. The shared network and router read the same 117 features. A separate gate bit switches the residual so a valid zero terrain vector remains distinguishable from a closed gate.

```math
X_t=[u_t,x_t,b_t v_t],\qquad w_t=\mathrm{softmax}(R(X_t))
```

```math
h_t=F(X_t)+b_t\sum_{i=1}^{4}w_{t,i}E_i(X_t),\qquad a_t=D(h_t)
```

The shared network has widths `512 → 256 → 128`. Each of four experts maps its input through a 64-unit hidden layer to a 128-dimensional residual. A single decoder maps the combined features to 16 commands. With the gate closed, both the terrain input and residual are zero. The GRU or RSSM keeps updating. Distillation copies the shared network, router, experts and decoder from the teacher.

### Terrain value heads and skill retention

The [terrain groups](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/moe_env.py) cover slopes, ordinary stairs and discrete obstacles, straight stairs and ledges or hurdles, and gaps. The [critic](source/z_rl_proof/proof_rl/models/terrain_critic.py) encodes the heightmap and privileged observations once. The terrain ID selects one scalar value head and identifies familiar terrain for the retention loss. The actor needs no terrain labels.

The [routing loss](source/z_rl_proof/proof_rl/algorithms/latent_moe.py) uses the mean weight $\bar w_i$ of expert $i$ across samples with an open gate. The loss is zero when all gates are closed.

```math
L_{\mathrm{bal}}=4\sum_{i=1}^{4}(\bar w_i-1/4)^2
```

When parkour resumes from warm-up, it keeps a frozen copy of the actor and its normalization statistics. On slopes, ordinary stairs and discrete obstacles, both actors receive the same observations and mask. The retention term averages the leg and wheel errors separately. Subsequent resumes keep the original reference.

```math
L_{\mathrm{keep}}=\mathbb{E}_{s\in B_{\mathrm{old}}}\left[L_{\mathrm{act}}(a_s,a_s^{\mathrm{ref}})\right]
```

```math
L_{\mathrm{teacher}}=L_{\mathrm{WF}}+10^{-4}L_{\mathrm{bal}}+\lambda L_{\mathrm{keep}}
```

$L_{\mathrm{WF}}$ denotes the baseline teacher PPO and auxiliary losses below. The default $\lambda$ is 0.1. With no warm-up reference or familiar samples the retention term is zero. Action distillation and vision PPO also add the routing loss with weight $10^{-4}$.

During teacher training, read `route_active` alongside `expert_0_usage` through `expert_3_usage`. The first reports the fraction of open gates. The others track routing weights across active samples. Compare both frameworks on familiar terrain, held-out courses and depth outages using the same terrains and seeds.

### Leg and wheel control

At each policy step the first 12 outputs specify hip, thigh and calf position offsets in front-right, front-left, rear-right, rear-left order (FR, FL, RR, RL). The last four drive the wheels in that same order. The position and velocity controllers have separate action delays.

```math
q^*=\mathrm{clip}(q_0+s\odot a_{\mathrm{leg}},-10,10)
```

```math
\omega^*=\mathrm{clip}(a_{\mathrm{wheel}}/r,-\omega_{\max},\omega_{\max})
```

The scale $s$ is 0.125 at the hips and 0.25 at the other leg joints. The reference wheel radius is $r$, and the external description supplies $\omega_{\max}$. A unit wheel action corresponds to 1 m/s at the rim. Mirroring swaps left and right and reverses only hip abduction. Proprioception uses wheel speeds because wheel angles accumulate over time.

The [rolling cost](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/rewards.py) approximates contact velocity from wheel motion as $v_c=v+\omega\times(0,0,-r)$. On level ground it penalizes horizontal slip, lost support and uneven front-to-rear loading. Its weight decreases with terrain relief under and ahead of the wheels, allowing the robot to lift a wheel over an obstacle. On straight obstacle lanes, progression depends on forward travel and lateral drift.

### Heightmap teacher

Physics runs at 200 Hz and the policy at 50 Hz. Each 53-element proprioceptive sample contains angular velocity, projected gravity, velocity commands, leg positions, all joint velocities and the previous action. Let $p_t$ denote ten normalized samples, $x_t$ the latest sample and $H_t$ the $9\times18$ heightmap.

```math
u_t=E_p(p_t),\qquad z_t=m_t\tanh(E_h(H_t))
```

```math
\bar{a}_t^T=f_T([u_t,x_t,z_t])
```

On eligible terrain, the teacher drops its terrain features for an entire episode with probability 0.4. Applying the mask after encoding makes the terrain vector exactly zero when $m_t=0$. The Proof-WF action head receives $32+53+32=117$ features. The critic always sees the full heightmap and 88 privileged observations.

[Teacher PPO](source/z_rl_proof/proof_rl/algorithms/wheeled.py) uses generalized advantage estimation with $\gamma=0.99$ and $\lambda=0.95$. The policy maximizes the clipped surrogate

```math
\rho_t=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\mathrm{old}}(a_t\mid o_t)}
```

```math
J_{\mathrm{clip}}=\mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\mathrm{clip}(\rho_t,0.8,1.2)\hat{A}_t\right)\right]
```

The first three proprioceptive features estimate base linear velocity. The next four estimate wheel loads. A coordination loss encourages mirrored leg motion during straight travel over laterally similar terrain, leaving the wheels free to steer. The entropy term uses $H_{\mathrm{leg}}+0.5H_{\mathrm{wheel}}$.

### Depth student and fallback

The [virtual camera](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/camera.py) produces $48\times27$ depth frames at 20 Hz. After cropping, blur, normalization and noise, the student receives two frames spaced two camera periods apart with zero or one extra frame of delay. The input shape is `[N, 2, 23, 44]`.

During training, `depth_corrupt` is aligned with the newest selected frame. **One means valid and zero means corrupted.** The teacher and the loss use this label. The student infers reliability from depth and proprioception alone.

A CNN and a GRU or RSSM predict the terrain feature $\mu_t$. A variance head predicts log variance $\ell_t$ clipped to $[-8,5]$. The gate combines the proprioceptive features, log variance and terrain estimate into a validity probability $q_t$. The gate starts closed, opens at 0.8 or above and closes below 0.5. Between these thresholds it retains its previous state.

```math
\tau_t=0.8-0.3g_{t-1},\qquad g_t=\mathbf{1}[q_t\ge\tau_t]
```

```math
a_t^S=f_S([u_t,x_t,g_t\mu_t])
```

For example, scores of 0.85, 0.62, 0.43 and 0.65 yield open, open, closed and closed. Closing the gate zeros the terrain contribution to the action head while the recurrent memory keeps updating.

### RSSM state update

The [RSSM memory](source/z_rl_proof/proof_rl/modules/rssm_memory.py) tracks a 128-dimensional deterministic state $d_t$ and a 32-dimensional posterior mean $s_t$. The transition advances the previous state. Proprioceptive features $u_t$ and depth features $c_t$ then update the posterior. Training and inference both use its mean.

```math
d_t=T(d_{t-1},s_{t-1}),\qquad s_t=P(d_t,u_t,c_t)
```

```math
\mu_t=\tanh(H([d_t,s_t]))
```

The resulting 32-dimensional terrain feature matches the GRU interface. In Proof-MoE the perception gate uses this feature to control the expert residual. Vision PPO restores both states and the gate for each replayed sequence. Episode resets clear only the affected environments.

### Distillation objective

The teacher uses the depth validity label as $m_t$. An invalid frame therefore gets a zero terrain target and the action of the teacher with its terrain branch disabled. We average the leg and wheel errors separately before combining them so that the twelve leg outputs and four wheel outputs have equal weight.

```math
L_{\mathrm{act}}=\frac{\mathrm{MSE}_{\mathrm{leg}}+\mathrm{MSE}_{\mathrm{wheel}}}{2}
```

```math
L_{\mathrm{var}}=\frac{1}{2}\left\langle(z_t-\mathrm{sg}(\mu_t))^2 e^{-\ell_t}+\ell_t\right\rangle
```

Here $\mathrm{sg}$ stops gradients and angle brackets denote the mean over samples and features. The reconstruction loss combines terrain feature error, variance loss and binary cross-entropy for the gate.

```math
L_{\mathrm{recon}}=2\,\mathrm{MSE}(\mu_t,z_t)+L_{\mathrm{var}}+\mathrm{BCE}(q_t,m_t)
```

After $k$ completed updates, the Proof-WF distillation loss is

```math
L_{\mathrm{distill}}=L_{\mathrm{recon}}+2\,\mathbf{1}[k\ge 500]\,L_{\mathrm{act}}
```

The teacher controls the robot for the first 500 updates while the student learns terrain features, variance and gating. Then the student acts, its action head unfreezes and the teacher labels states visited by the student. The proprioceptive encoder and its normalization statistics remain frozen during distillation.

### Recurrent PPO after distillation

[Vision PPO](source/z_rl_proof/proof_rl/algorithms/vision_ppo.py) adds exploration noise to the student’s action mean and optimizes the student on its own trajectories. The critic fits returns separately. The action loss anchors the policy to its teacher while the other terms preserve terrain, velocity and support estimates.

```math
L_{\mathrm{aux}}=0.1L_{\mathrm{vel}}+0.1L_{\mathrm{load}}+0.05L_{\mathrm{pair}}
```

```math
L_{\mathrm{vision}}=-J_{\mathrm{clip}}+L_{\mathrm{act}}+0.05L_{\mathrm{recon}}+L_{\mathrm{aux}}
```

The auxiliary loss $L_{\mathrm{aux}}$ combines velocity estimation, wheel load estimation and left-right leg coordination. The reconstruction term $L_{\mathrm{recon}}$ is the same as in distillation. The proprioceptive encoder can adapt during this stage. Its normalization statistics remain fixed.

## Code guide and troubleshooting

| Location | What to change |
| --- | --- |
| [Training options](scripts/z_rl/project_args.py) · [Task registration](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/__init__.py) | Training stages, task IDs and runner selection |
| [Go2W interface](source/proof_parkour/proof_parkour/assets/go2w.py) · [Actions](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/actions.py) · [Observations](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/observations.py) | Joints, axes, scaling and history layout |
| [Scene](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/scene.py) · [Terrain](source/proof_parkour/proof_parkour/utils/terrains/terrains_cfg.py) · [Events](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/events.py) | Terrain generation, contact sensing, dynamics randomization and camera faults |
| [Training settings](source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/go2w_parkour/agents.py) · [Models](source/z_rl_proof/proof_rl/models/) · [Algorithms](source/z_rl_proof/proof_rl/algorithms/) | Teacher, recurrent models, distillation weights and vision PPO |

- **No tasks listed.** Check the active interpreter and both editable installations. Task discovery runs before the robot model is loaded.
- **Model loading fails.** Check `GO2W_URDF`, the adjacent meshes and the Unitree revision. The standard Go2 lacks the four driven wheel joints.
- **GPU memory runs out.** Reduce `--num_envs` first, then decrease `image_batch_size` in `agents.py`. Depth rollouts use host memory by default.
- **Checkpoint shapes differ.** Check the task, action order, input resolution and memory type. GRU and RSSM use different recurrent states.

## Acknowledgments and license

We thank Siyuan Wang, Dongjie Zhu, Jinxuan Lu, Wenjun Xu and Jiankun Wang for open-sourcing [PROOF](https://github.com/syw-robotics/proof-loco). Both frameworks build on the masked heightmap teacher, depth distillation and perceptual fallback described in their [paper](https://arxiv.org/abs/2611.18305).

We also thank the teams behind Isaac Lab, LocoLab, Z-RL, [rsl_rl](https://github.com/leggedrobotics/rsl_rl), assetx and Unitree. The camera observation pipeline and virtual obstacles draw on [InstinctLab](https://github.com/project-instinct/InstinctLab).

The training code retains the upstream copyright notices under the [BSD 3-Clause License](LICENSE). External dependencies and robot assets have their own licenses.
