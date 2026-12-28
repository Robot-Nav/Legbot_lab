# SelfRighting · Wheeled quadrupeds

[All skills](../README.md)　|　**English** · [简体中文](README_cn.md)　|　[Sim2Sim](#self-righting) · [Algorithm](#observations-and-learning) · [Training](#training) · [Source files](#source-files)

[![Task code: Apache 2.0](https://img.shields.io/badge/Task_code-Apache%202.0-blue.svg)](LICENSE)
[![RSL-RL: BSD-3-Clause](https://img.shields.io/badge/RSL--RL-BSD--3--Clause-4263aa.svg)](RSL_RL_LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3-00695C)](https://github.com/google-deepmind/mujoco)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.3.2-568203?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)

[SelfRighting](train.py) trains a wheeled quadruped to roll upright, transfer its weight to the wheels and come to rest. The student policy reads four frames of body motion, joint states and past actions. [robot.py](robot.py) builds a generic robot directly in the USD scene from boxes, capsules and cylinders. No external URDF, mesh files or pretrained weights are required.

## Self-righting

[![Sim2Sim preview of a roll from the back to standing. Open the full video.](assets/preview.webp)](https://raw.githubusercontent.com/Robot-Nav/Legbot_lab/Loco-skill/SelfRighting/assets/sim2sim.mp4)

**[Watch the full video · 9.6 s · 720p](https://raw.githubusercontent.com/Robot-Nav/Legbot_lab/Loco-skill/SelfRighting/assets/sim2sim.mp4)**　Back, left side and right side

The video shows a policy trained in Isaac Lab and run in closed loop in MuJoCo. It replays the resulting motion with simplified geometry. The demonstration used a different robot from the training example. Its model and policy weights are excluded.

### Rolling upright and coming to rest

An upright robot can still be spinning its wheels. Even with all four wheels on the ground, it can coast away. Episodes run to timeout so that the policy keeps receiving feedback after it stands up.

1. **Settle.** Start on either side, on the back or pitched forward or backward, with random yaw. For the first 0.8 seconds, leg targets follow measured angles and wheel speed targets stay at zero. The probability of a start on the back rises from 15% to 45% over 2,000 updates.
2. **Roll.** Every 20 ms the policy outputs three joint position targets and a wheel speed target per limb. Each leg target is limited by the current joint angle, speed limit and joint range. The wheels can help initiate the roll.
3. **Stand and brake.** Near standing height the policy earns more for supporting weight on all four wheels, returning the legs to their reference pose and holding the body still. Penalties for wheel spin and repeated kicks ramp up over time.

Let $u$ be the cosine of the angle between the body’s vertical axis and world up, $h$ the base height and $h_0$ the reference height of the example robot in its standing pose. The [reward](task.py) separates orientation from standing height.

```math
O=1-\frac{\arccos(u)}{\pi},\qquad
S=\max(u,0)^2\exp\!\left[-\left(\frac{h-h_0}{0.25h_0}\right)^2\right]
```

$O$ goes from zero on the back through 0.5 on the side to one when upright. A robot lying on its belly can have high $O$ and low $S$. With leg pose similarity $P$, fraction of loaded wheels $C$ and body stillness $B$, the main reward is

```math
R_{\mathrm{main}}=2O+S(1+P+C+2PCB).
```

The full reward also accounts for braking, quiet four-wheel support, joint motion, effort, impacts, action changes and joint limits. The self-righting and effort terms activate after settling.

### Observations and learning

| Input | Width | Contents |
| --- | ---: | --- |
| `single_obs` | 57 | Angular velocity, projected gravity, three zero command slots, joint position errors, joint velocities and previous action. Wheel angles are masked and wheel speeds retained. |
| `policy` | 228 | Four frames per signal, concatenated by signal. The actor reads the latest frame from this same history. |
| `critic` | 109 | Clean current frame plus linear velocity, joint acceleration, torque, wheel contact history and peaks, and base height. |

The teacher and student collect rollouts in parallel, with three teacher environments per student environment by default. The [teacher encoder](model.py) reads simulator state $c_t$. The student's [gate](moe.py) uses four frames of proprioception $H_t$ to assign weights $w$ to eight experts. Let $N$ denote $L_2$ normalization.

```math
z_T=N(T(c_t)),\qquad w=\mathrm{softmax}(G(H_t)).
```

The student normalizes the weighted sum of the experts' outputs. The shared actor $D$ takes the 32-dimensional vector $z_T$ or $z_S$ together with the latest frame $x_t$ and predicts the mean action $\mu_t$.

```math
z_S=N\left(\sum_{k=1}^{8}w_k E_k(H_t)\right),\qquad
\mu_t=D([z,x_t]).
```

The [trainer](ppo.py) collects 24 control steps per update and computes generalized advantage estimates $A$. Let $r$ be the ratio of the new policy's action density to the old one and $\hat{r}=\min(1.2,\max(0.8,r))$. PPO averages the clipped surrogate separately for each group and adds the two means. This gives both groups equal weight despite the larger teacher population.

```math
L_\pi=-\sum_{g\in\{T,S\}}\mathbb{E}_g
\left[\min(rA,\hat{r}A)\right].
```

The teacher then computes targets $z_T$ on states visited by the student. A separate optimizer updates only the student encoder, treating these targets as constants. The mean squared error averages over the minibatch and all 32 latent coordinates. The second term penalizes imbalance in the batch mean weights $\bar{w}_k$. Individual frames can still favor a few experts.

```math
L_S=\mathrm{MSE}(z_S,z_T)
+\frac{0.01}{8}\sum_{k=1}^{8}\left(\bar{w}_k-\frac{1}{8}\right)^2.
```

At inference the student extracts the latest frame from its four-frame history. It runs without the teacher encoder or the value network.

## Training

Use Python 3.11, [Isaac Lab 2.3.2](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html) with its matching Isaac Sim runtime, PyTorch 2.7, NumPy and TensorDict. Configure and activate the simulator environment first. Keep its PyTorch installation. The MoE-CTS trainer is included. You can train without installing RSL-RL or MuJoCo separately. Run the commands below from the repository root after cloning.

```bash
git clone --branch Loco-skill --single-branch https://github.com/Robot-Nav/Legbot_lab.git
cd Legbot_lab
python -m pip install "tensordict==0.12.2"
python -m SelfRighting.train --help
```

Run a short check of the scene, policy updates and checkpoint writer. `--device cpu` runs physics and learning on the CPU. Isaac Sim still requires a supported host.

```bash
python -m SelfRighting.train --device cpu --num-envs 16 \
  --iterations 3 --output SelfRighting/runs/quick
```

Resume for one more update. `--iterations` is the total target. Resuming restores the model, both optimizers and fall curriculum, then samples fresh episodes.

```bash
python -m SelfRighting.train --device cpu --num-envs 16 \
  --resume SelfRighting/runs/quick/model_000003.pt \
  --iterations 4 --output SelfRighting/runs/quick
```

Start a GPU run in a separate directory. Adjust the environment count to available memory, using at least four environments. The example saves a checkpoint every 300 updates and at the end of training. Change the interval with `--save-every`.

```bash
python -m SelfRighting.train --device cuda:0 --num-envs 2048 \
  --iterations 12000 --save-every 300 --output SelfRighting/runs/self_righting
```

## Source files

| Source | Role |
| --- | --- |
| [train.py](train.py) · [runner.py](runner.py) | Simulator launch, training loop, checkpoints and resume |
| [robot.py](robot.py) | Example robot geometry, joint limits and reference pose |
| [env.py](env.py) · [task.py](task.py) | Scene, motor targets, observations, fall sampling and reward |
| [model.py](model.py) · [moe.py](moe.py) | Teacher, student experts, shared actor and critic |
| [storage.py](storage.py) · [ppo.py](ppo.py) | Grouped sampling, advantages, PPO and distillation |

## Credits and licenses

The training design draws on [Concurrent Teacher-Student Reinforcement Learning](https://arxiv.org/abs/2405.10830). Thanks to the [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [PyTorch](https://pytorch.org/), [TensorDict](https://github.com/pytorch/tensordict), [RSL-RL](https://github.com/leggedrobotics/rsl_rl) and [MuJoCo](https://github.com/google-deepmind/mujoco) communities. Task code follows [Apache 2.0](LICENSE). Training components adapted from RSL-RL retain [BSD-3-Clause](RSL_RL_LICENSE). See individual source headers.
