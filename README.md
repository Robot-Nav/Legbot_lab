# CATS · 轮足机器人平地运控与盲爬高台

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](CATS/LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.8-00695C)](https://github.com/google-deepmind/mujoco)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.3.2-568203?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)

[测试视频](#测试视频) · [项目简介](#项目简介) · [运行步骤](#运行步骤) · [算法原理](#算法原理) · [课程与接触判定](#课程与接触判定) · [代码结构](#代码结构) · [参考与致谢](#参考与致谢)

---

## 测试视频

<img width="900" height="500" alt="轮足机器人盲爬高台测试视频封面" src="https://github.com/user-attachments/assets/8f4a98a5-ffd7-497d-acbb-ffec2b0934d2" />

[在 B 站观看测试视频](https://www.bilibili.com/video/BV1vsUuzoEre/?spm_id_from=333.1387.homepage.video_card.click)

## 项目简介

CATS 训练轮足机器人用一套策略完成平地行驶、登台和台面恢复滚行。**盲爬**指学生策略只接收速度指令和本体观测。它要从前轮转速下降、关节跟踪误差和机身姿态变化中判断何时需要抬腿，输入中没有相机图像、台阶高度或到台边的距离。

V8 将行驶和登台的切换放在学生编码器中。四个专家先融合隐状态，再由共享解码器一次生成全部关节目标。

仿真示例使用仓库已有的 [Go2W 模型](resources/go2w_description)。MuJoCo 和 Isaac Lab 共用任务、策略和训练器。训练可以从零开始，门控样本由仿真在线采集。

## 运行步骤

### 1. 获取代码

```bash
git clone --branch CATS --single-branch https://github.com/Robot-Nav/Legbot_lab.git
cd Legbot_lab
```

从仓库根目录运行以下命令。`CATS/robot.py` 读取 `resources/go2w_description` 中的关节描述和车轮网格，运行时构建碰撞模型。请保持这两个目录的相对位置。

### 2. 选择仿真后端

| 后端 | 运行环境 | 用途 |
| --- | --- | --- |
| MuJoCo | Python 3.11、PyTorch、NumPy、MuJoCo 3.8 | 在 CPU 上检查任务、调试策略或训练 |
| Isaac Lab | Python 3.11、Isaac Lab 2.3.2、配套的 Isaac Sim、PyTorch 和 NumPy | 通过 PhysX 并行采集轨迹 |

**MuJoCo**

在 Linux 下建立独立环境，运行三次短更新，依次经过专家训练、门控训练和联合微调。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.7,<3" "numpy>=2,<3" "mujoco==3.8.1"
python -m CATS.train --backend mujoco --num-envs 16 --steps 64 \
  --iterations 3 --stages 1 1 --output runs/quick_v8
```

终端会依次打印 `phase=experts`、`phase=gate` 和 `phase=joint`，并写入 `runs/quick_v8/model_000003.pt`。这个配置用于验证训练流程。正式训练使用新的输出目录和完整阶段长度。

```bash
python -m CATS.train --backend mujoco --num-envs 32 --steps 64 \
  --iterations 1500 --stages 600 300 --output runs/mujoco_v8
```

**Isaac Lab**

按 [Isaac Lab 安装说明](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html) 配置并激活仿真环境。保留环境自带的 PyTorch 和 Python 搜索路径。以下命令使用 CPU 验证三个阶段。

```bash
python -m CATS.train --backend isaac --device cpu --num-envs 16 \
  --steps 32 --iterations 3 --stages 1 1 --output runs/isaac_v8
```

在已配置 CUDA 的机器上，可按显存调整并行环境数。

```bash
python -m CATS.train --backend isaac --device cuda:0 --num-envs 256 \
  --steps 64 --iterations 1500 --stages 600 300 --output runs/gpu_v8
```

### 3. 续训与参数

```bash
python -m CATS.train --resume runs/quick_v8/model_000003.pt \
  --iterations 4 --output runs/quick_v8
python -m CATS.train --help
```

`--iterations` 指累计更新次数。上例从第 3 次更新继续到第 4 次。检查点保存模型、优化器、参考策略、课程进度、门控样本和代价均值。续训使用 V8 检查点，沿用保存的后端和阶段长度，仿真从新回合开始。GPU 续训需再次指定 `--device cuda:0`。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--num-envs` | `16` | 师生环境成对分配，取不小于 8 的偶数。用 32 的倍数可覆盖完整任务组合 |
| `--steps` | `64` | 每次更新前，每个环境采集的控制步数 |
| `--stages` | `600 300` | 专家和门控阶段的更新次数，其余更新用于联合微调 |
| `--max-height` | `0.30` | 上台课程的采样上限，单位为米。此值只描述训练地形 |
| `--motor-budget`、`--contact-budget` | `8.0`、`5.0` | 每回合的折扣电机代价和接触代价预算 |
| `--smoothness` | `0.02` | 相邻学生动作的平滑损失权重 |
| `--balance` | `0.01` | 组内专家负载均衡损失权重 |
| `--save-every` | `50` | 检查点保存间隔。最后一次更新也会保存 |

## 算法原理

### 从轮速反馈到隐状态

策略每 20 ms 更新一次。仿真器在两次更新之间执行 4 个物理子步。历史窗口 $H_t$ 保存最近 6 帧，每帧 57 维。学生从每帧取出机身角速度、投影重力、速度指令、腿关节位置偏差、全部关节速度和上一步执行目标，共 53 维。编码器和解码器都跳过 4 个绝对轮角，避免轮角绕回时产生跳变。

[StudentMoEEncoder](CATS/model.py) 用 GRU 提取历史特征，四个专家各输出一个 32 维向量 $e_{t,i}$。门控网络同时处理两类信息。

- 时序分支跟踪速度指令、姿态、关节运动及目标与实际响应之间的误差。
- 左右前轮共用反馈网络。每侧比较前轮目标与实测轮速、同侧前后轮速差、前腿位置误差和关节速度。左右响应通过平滑最大值合并，保留单侧先受阻的信号。

门控使用窗口内最近两个时刻的分数，前一时刻占四分之一，当前时刻占四分之三。令 $g_t$ 表示地形组权重，$u_t^D$ 和 $u_t^T$ 分别表示行驶组与地形组的两个组内分数。四个专家在每一步都参与计算。

$$
w_t = \left[(1-g_t)\operatorname{softmax}(u_t^D),\quad
g_t\operatorname{softmax}(u_t^T)\right], \qquad \sum_{i=1}^4 w_{t,i}=1
$$

$$
m_t = \sum_{i=1}^4 w_{t,i} e_{t,i}, \qquad
z_t = \frac{m_t}{\sqrt{\lVert m_t\rVert_2^2+10^{-4}}}
$$

### 共享动作解码器

融合后的隐状态 $z_t$ 与当前帧的 53 维观测 $x_t$ 进入同一个解码器。轮速基准由前进速度、偏航角速度、车轮横向位置及半径计算。解码器学习腿部目标和相对基准轮速的修正量。

$$
\mu_t = \operatorname{clip}\left(D_\theta(x_t,z_t) +
[\,0_{12},\,v^{\mathrm{wheel}}_t\,],-5,5\right)
$$

学生推理入口 `CATS.forward(history)` 接受 `[B, 6, 57]`，输出 `[B, 16]`。前 12 维为归一化腿关节位置偏移，后 4 维为归一化轮速目标。仿真任务再执行启动插值、目标滤波和关节限幅。

### 平滑与专家分工

平滑项比较同一回合、速度指令相同的相邻两次学生决策。训练器保留每条样本的真实后继帧，打乱小批量后仍能重建对应历史。损失作用于解码后的策略均值，排除探索噪声和回合重置的影响。

$$
L_{\mathrm{smooth}} =
\mathbb E_{t\in\mathcal P}
\left[\operatorname{SmoothL1}_{0.25}
\left(\frac{\mu_{t+1}-\mu_t}{\sigma_0}\right)\right]
$$

$\mathcal P$ 是满足上述条件的相邻样本对，$\sigma_0$ 为初始探索标准差。触轮后仍保留真实的动作变化，大变化落在损失的线性区间。负载均衡只约束同组两个专家的批次平均权重，行驶和登台的时间占比由任务决定。

### 并行师生训练

教师和学生在独立的仿真环境中同时采样，使用同一个动作解码器。教师编码器读取仿真特权信息。学生根据本体历史估计速度、接触状态和轮底离地距离。近期发生接触时，学生用余弦距离对齐教师隐状态。其余时刻用同一回合的下一帧做原型预测，通过 Sinkhorn 分配平衡各原型的样本。

| 阶段 | 更新方式 |
| --- | --- |
| `experts` | 联合训练学生专家、门控、教师编码器和共享解码器，逐步撤去触轮后的短时抬升引导 |
| `gate` | 固定专家、教师和解码器，根据在线触轮样本和历史阶段样本细化路由 |
| `joint` | 降低策略学习率，联合微调。用阶段开始时的学生策略约束平地、下台、接近和台面滚行时的动作漂移 |

三个阶段都更新收益和代价价值网络。左右镜像约束比较学生最终动作和地形组权重。接触监督只使用动作采样前已观测到的事件。门控的触轮起始标签来自本次采样，历史重放用于接近、后轮跟进和台面滚行。

### 带代价约束的 PPO

令 $r_t$ 为新旧策略对已采样动作的概率密度比，$\bar r_t=\operatorname{clip}(r_t,0.8,1.2)$。收益优势和两类代价优势都用广义优势估计计算。收益项采用裁剪下界，代价项采用裁剪上界。

$$
L_R = \mathbb{E}_t\!\left[\min(r_t A^R_t,\bar r_t A^R_t)\right]
$$

$$
L_C = \frac{1}{|\mathcal G|}\sum_{k\in\mathcal G}\sum_{j}
\left[\mathbb{E}_{t\in k}\!\left[\max(r_t A^{C_j}_t,\bar r_t A^{C_j}_t)\right]
+ \Delta_{k,j}\right]_+
$$

策略损失的核心为 $-L_R+\lambda L_C$。$j$ 分别表示电机力矩负荷和接触代价，$\mathcal G$ 按平地、上台、下台及师生身份分组。$\Delta_{k,j}$ 是由完整回合折扣代价与预算之差换算得到的归一化偏差。每组先取正部 $[x]_+=\max(x,0)$，再对组求平均，避免某组的低代价抵消另一组的超额代价。

## 课程与接触判定

训练同时采样平地直行、转向、倒车、制动、前轮搭台、完整登台、复合指令和下台任务。上台任务混合使用分级课程和随机高度，起始距离与摩擦系数在重置时重新采样。

| 过程 | 仿真中用于训练的判据 |
| --- | --- |
| 接近 | 跟踪平地速度指令，鼓励前轮保持接地并向前伸出 |
| 触轮与抬升 | 对照前轮位置和反向接触力，按物理子步区分轮先接触与腿先碰撞。短时引导只奖励实际抬升进度 |
| 前轮承重 | 检查两只前轮在台面上的持续支撑，区分短暂擦过与稳定搭台 |
| 后轮跟进 | 高台要求先建立前轮支撑，再确认后轮登台。重复起落不能重复获取同一段进度奖励 |
| 恢复滚行 | 完整登台任务要求四轮在台面承重、机身稳定并继续向前滚行。带刹停指令的任务还会检查登台时序 |

车轮接触台壁是判断受阻的线索。课程分别统计轮胎水平冲击、腿部碰撞的峰值、持续时间和超额冲量。轻微擦碰后恢复承重仍可获得晋级积分，较重但受控的接触减少积分，过载或失稳会中断晋级。仿真代价按模型重量归一化，不能直接换算为实机允许撞击力。

## 代码结构

| 文件 | 职责 |
| --- | --- |
| [train.py](CATS/train.py) | 命令行、后端选择、保存与恢复 |
| [robot.py](CATS/robot.py) | Go2W 关节顺序、控制量缩放、碰撞几何 |
| [mujoco_env.py](CATS/mujoco_env.py) · [isaac_env.py](CATS/isaac_env.py) | 物理步进、接触采样与局部重置 |
| [task.py](CATS/task.py) | 指令采样、观测历史、奖励和回合终止 |
| [course.py](CATS/course.py) | 接触时序、轮组承重转移与课程晋级 |
| [model.py](CATS/model.py) | 稠密 MoE 学生编码器、教师编码器、共享动作解码器和价值网络 |
| [ppo.py](CATS/ppo.py) | 轨迹采集、优势估计、代价约束和分阶段更新 |

## 参考与致谢

感谢 [PyTorch](https://pytorch.org/)、[MuJoCo](https://github.com/google-deepmind/mujoco) 和 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 提供训练与物理仿真工具，也感谢 [robot_lab](https://github.com/fan-ziqi/robot_lab) 和 [RSL-RL](https://github.com/leggedrobotics/rsl_rl) 提供的轮足任务和强化学习实现参考。

- [CTS](https://arxiv.org/abs/2405.10830) 探讨腿式机器人运动控制中的并行师生强化学习。
- [CTS-MoE](https://arxiv.org/abs/2606.19633) 研究稠密专家路由与跨地形动作衔接。CATS 使用本体反馈，在学生编码器内融合隐状态。
- [P3O](https://www.ijcai.org/proceedings/2022/520) 给出带代价约束的近端策略优化方法。
- [SWAP](https://arxiv.org/abs/2606.19928) 研究机器人跑酷中的对称等变世界模型。CATS 借鉴其中的对称性思路，对动作和门控施加镜像约束。
- [MUJICA](https://arxiv.org/abs/2605.13058) 研究轮足机器人多技能控制，为平地行驶与登台之间的技能衔接提供参考。

## 许可

`CATS/` 目录中的训练源码按 [Apache License 2.0](CATS/LICENSE) 授权。仓库原有资源、第三方模型和依赖库各自沿用原许可。
