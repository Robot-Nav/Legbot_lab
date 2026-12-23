# CATS · 轮足机器人平地运控与盲爬高台

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](CATS/LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.8-00695C)](https://github.com/google-deepmind/mujoco)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.3.2-568203?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)

[测试视频](#测试视频) · [项目简介](#项目简介) · [算法原理](#算法原理) · [课程与接触判定](#课程与接触判定) · [运行步骤](#运行步骤) · [代码结构](#代码结构) · [参考与致谢](#参考与致谢)

---

## 测试视频

<img width="900" height="500" alt="轮足机器人盲爬高台测试视频封面" src="https://github.com/user-attachments/assets/8f4a98a5-ffd7-497d-acbb-ffec2b0934d2" />

[在 B 站观看测试视频](https://www.bilibili.com/video/BV1vsUuzoEre/?spm_id_from=333.1387.homepage.video_card.click)

## 项目简介

CATS 训练轮足机器人用一套策略完成平地行驶、登台和台面恢复滚行。**盲爬**指学生策略只接收速度指令和本体观测。它要从前轮转速下降、关节跟踪误差和机身姿态变化中判断何时需要抬腿，输入中没有相机图像、台阶高度或到台边的距离。

CATS 通过**并行师生强化学习（CTS）**训练学生策略。学生编码器采用稠密混合专家（MoE）结构，包含**两个行驶专家和两个地形专家**。门控网络根据本体反馈调整四个专家的权重，共享解码器从融合后的隐状态生成腿部和车轮目标。训练器通过 **P3O** 分别约束电机负荷和接触代价。

仿真示例使用仓库已有的 [Go2W 模型](resources/go2w_description)。MuJoCo 和 Isaac Lab 共用任务、策略和训练器。训练可以从零开始，门控样本由仿真在线采集。

## 算法原理

### 1. 基础感知与受阻识别

机器人接到前进指令后，前轮转速下降可能来自减速、打滑或遇到障碍。为了区分这些情况，[学生编码器](CATS/model.py) 连续观察 6 帧数据，每 20 ms 更新一次动作。每帧保留 57 维原始观测，学生跳过 4 个会周期性绕回的绝对轮角，使用其余 53 维。

| 本体观测 | 维数 | 提供的线索 |
| --- | ---: | --- |
| 机身角速度、投影重力 | 6 | 机身是否俯仰、侧倾或转向 |
| 速度指令 | 3 | 当前希望机器人怎样运动 |
| 腿关节位置偏差、全部关节速度 | 28 | 前腿是否受阻、前后轮转速是否出现分化 |
| 上一步执行目标 | 16 | 目标轮速与实际轮速、目标腿姿与实际腿姿之间的偏差 |

以左前轮先碰到台阶为例。如果前进指令保持不变，左前轮转速下降，同侧后轮仍在转动，前腿关节也开始偏离目标，门控网络就有了提高地形组权重的依据。左右前轮共用一套反馈网络，两侧响应通过平滑最大值合并。时序分支用 GRU 跟踪这些变化，结合最近两帧的门控分数，连续调整两组专家的占比。

### 2. 并行师生强化学习（CTS）

教师与学生在不同的仿真环境中同时采样，采用各自的编码器，共用一个动作解码器。两者都通过环境奖励学习运动控制。

| 训练角色 | 可用信息 | 学习目标 |
| --- | --- | --- |
| 教师 | 仿真器提供的机身速度、轮底离地距离、接触载荷、地形剖面等 | 将地形与支撑状态编码为 32 维隐状态 |
| 学生 | 速度指令和本体观测历史 | 利用可测的运动响应推断隐状态，并辅助估计机身速度、接触状态和轮底离地距离 |

接触前，学生通过预测同一回合的下一帧特征学习运动规律。近期出现触轮、前轮搭台或碰撞信号后，训练器用余弦距离对齐学生隐状态和教师隐状态。推理时只运行学生策略。

### 3. 四专家稠密混合（Dense MoE）

[`StudentMoEEncoder`](CATS/model.py) 用一个 GRU 将观测历史编码成 96 维特征，再交给四个独立的多层感知机。每个专家都经过 64 维隐藏层，输出一个 32 维向量。**四个专家每一步都参与计算，融合发生在动作解码之前。**

| 专家 | 所属组 | 组级监督来自哪些阶段 | 最终权重 |
| --- | --- | --- | --- |
| 专家 1 | 行驶组 | 平地行驶、接近台阶、台面滚行 | (1 − g) × p |
| 专家 2 | 行驶组 | 平地行驶、接近台阶、台面滚行 | (1 − g) × (1 − p) |
| 专家 3 | 地形组 | 前轮触台与搭台、后轮推进与登台 | g × q |
| 专家 4 | 地形组 | 前轮触台与搭台、后轮推进与登台 | g × (1 − q) |

门控网络将时序分数与前轮反馈合并，用 Sigmoid 得到 0 到 1 之间的地形组权重 g。行驶组分得剩余权重。两个组各自用 Softmax 分配组内份额。p 是专家 1 在行驶组内的份额，q 是专家 3 在地形组内的份额。训练标签只监督组别，组内两个专家自行学习分工。前轮搭台和后轮登台都可以同时用到专家 3 和专家 4。

例如，若地形组占 60%，行驶组内部按 3 比 1 分配，地形组内部各占一半，四个专家的权重依次为 **30%、10%、30%、30%**。负载均衡项只比较同组专家在一批学生样本上的平均权重，允许平地和登台场景使用不同的组间比例。

将四个专家的输出向量 e 按权重 w 相加，再归一化得到学生隐状态 z。

```math
m = \sum_{i=1}^{4} w_i e_i, \qquad
z = \frac{m}{\sqrt{\sum_{j=1}^{32} m_j^2 + 10^{-4}}}
```

### 4. 共享解码与动作平滑

[`ActionDecoder`](CATS/model.py) 将当前帧的 53 维输入 x 与 32 维隐状态 z 拼接，一次生成 16 维动作修正量。基准向量 b 的前 12 维为零，后 4 维由前进速度、偏航角速度、轮距和轮半径按差速运动关系计算。两者相加后逐维限幅，得到策略均值。

```math
\mu = \min(5,\max(-5,D_\theta(x,z)+b))
```

`CATS.forward(history)` 的输入形状为 `[B, 6, 57]`，输出形状为 `[B, 16]`。前 12 维对应腿关节位置偏移，后 4 维对应车轮速度目标。仿真任务再将归一化动作换算为关节控制目标。

训练器保留每条样本的真实后继帧，只比较**同一回合、指令不变**的相邻学生决策。平滑项对策略均值计算，避免把探索噪声当成动作抖动。

```math
L_s = E_{t,i}\left[\rho_{0.25}\left(\frac{\mu_{t+1,i}-\mu_{t,i}}{0.2}\right)\right]
```

这里对有效时刻 t 和动作维度 i 取平均。分母 0.2 是初始探索标准差。ρ 表示 Smooth L1 损失，归一化变化量的绝对值小于 0.25 时使用二次项，超过该值后线性增长，给触轮后的快速调整留出余量。

### 5. PPO 与 P3O 接触代价

[训练器](CATS/ppo.py) 用 PPO 学习速度跟踪、姿态稳定、前轮承重、后轮跟进和恢复滚行。P3O（带惩罚项的近端策略优化）另外约束两类代价，降低策略依赖持续大力矩或猛烈撞击的倾向。

| 代价 | 每个控制周期如何计算 |
| --- | --- |
| 电机负荷 | 计算各关节力矩绝对值与力矩上限之比，累加超过 0.8 的部分 |
| 接触代价 | 取腿部碰撞和同侧前后轮互撞中的最大接触力，计算超过阈值的部分并按机器人重量归一化。机身碰撞另加一项 |

记 F 为上述接触力峰值，F₀ 为碰撞阈值，M 为机器人质量，g₀ 为重力加速度。机身碰撞超过阈值时，指示量 I 取 1，否则取 0。

```math
c = \max\left(0,\frac{F-F_0}{M g_0}\right) + I
```

车轮正常承重和轮胎接触台壁有助于登台。训练器单独处理前轮撞击台壁的水平载荷，过大的冲击会扣减奖励并影响课程晋级。

收益与代价都使用广义优势估计。用 A 表示优势，令 r 为新旧策略对同一采样动作的概率密度比，带横线的比值表示将 r 限制在 0.8 到 1.2 之间。PPO 对收益优势取两项中的较小值，P3O 对代价优势取较大值。E 表示对批次样本取平均，带下标的 E 表示在指定组内取平均。

```math
L_R = E\left[\min(r A^R,\bar r A^R)\right]
```

```math
Q_{k,j} = E_k\left[\max(r A^{C_j},\bar r A^{C_j})\right]
```

k 表示按平地、上台、下台与师生身份划分的样本组，j 表示代价类型。预算偏差 Δ 由完整回合的平均折扣代价减去预算，再换算到与代价优势相同的归一化尺度。每组分别计入超出预算的部分，最后对当前批次出现的 K 个组求平均。

```math
L_C = \frac{1}{K}\sum_{k=1}^{K}\sum_{j=1}^{2}\max(0,Q_{k,j}+\Delta_{k,j})
```

```math
L_{\pi} = -L_R + \lambda L_C
```

λ 由 `--penalty` 设置。平地样本的低接触代价无法抵消登台样本的超额代价。完整训练目标还包括价值回归、探索熵、师生对齐、门控监督、动作平滑、组内负载均衡和左右镜像约束。

### 6. 分阶段训练

| 阶段 | 更新方式 |
| --- | --- |
| `experts` | 联合训练四个学生专家、门控、教师编码器和共享解码器，逐步撤去触轮后的短时抬升引导 |
| `gate` | 固定专家、教师和解码器，使用当前触轮样本和历史阶段样本细化门控 |
| `joint` | 降低策略学习率，联合微调。用阶段开始时的学生策略约束平地、下台、接近和台面滚行中的动作漂移 |

三个阶段都更新收益和代价价值网络。触轮起始标签只取自当前采样，历史重放覆盖接近、后轮跟进和台面滚行。动作执行后检测到的接触从下一次决策开始生效。

## 课程与接触判定

训练同时采样平地直行、转向、倒车、制动、前轮搭台、完整登台、复合指令和下台任务。上台任务混合使用分级课程和随机高度，起始距离与摩擦系数在重置时重新采样。

| 过程 | 仿真中用于训练的判据 |
| --- | --- |
| 接近 | 跟踪平地速度指令，鼓励前轮保持接地并向前伸出 |
| 触轮与抬升 | 对照前轮位置和反向接触力，按物理子步区分轮先接触与腿先碰撞。短时引导只奖励实际抬升进度 |
| 前轮承重 | 检查两只前轮在台面上的持续支撑，区分短暂擦过与稳定搭台 |
| 后轮跟进 | 高台要求先建立前轮支撑，再确认后轮登台。重复起落不能重复获取同一段进度奖励 |
| 恢复滚行 | 完整登台任务要求四轮在台面承重、机身稳定并继续向前滚行。带刹停指令的任务还会检查登台时序 |

车轮接触台壁是判断受阻的线索。课程分别统计轮胎水平冲击、腿部碰撞的峰值、持续时间和超额冲量。轻微擦碰后恢复承重仍可获得晋级积分，较重但受控的接触减少积分，过载或失稳会中断晋级。碰撞力的超额部分按模型重量归一化，不能直接换算为实机允许撞击力。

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
  --iterations 3 --stages 1 1 --output runs/cats_quick
```

终端会依次打印 `phase=experts`、`phase=gate` 和 `phase=joint`，并写入 `runs/cats_quick/model_000003.pt`。这个配置用于验证训练流程。正式训练使用新的输出目录和完整阶段长度。

```bash
python -m CATS.train --backend mujoco --num-envs 32 --steps 64 \
  --iterations 1500 --stages 600 300 --output runs/cats_mujoco
```

**Isaac Lab**

按 [Isaac Lab 安装说明](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html) 配置并激活仿真环境。保留环境自带的 PyTorch 和 Python 搜索路径。以下命令使用 CPU 验证三个阶段。

```bash
python -m CATS.train --backend isaac --device cpu --num-envs 16 \
  --steps 32 --iterations 3 --stages 1 1 --output runs/cats_isaac
```

在已配置 CUDA 的机器上，可按显存调整并行环境数。

```bash
python -m CATS.train --backend isaac --device cuda:0 --num-envs 256 \
  --steps 64 --iterations 1500 --stages 600 300 --output runs/cats_gpu
```

### 3. 续训与参数

```bash
python -m CATS.train --resume runs/cats_quick/model_000003.pt \
  --iterations 4 --output runs/cats_quick
python -m CATS.train --help
```

`--iterations` 指累计更新次数。上例从第 3 次更新继续到第 4 次。检查点保存模型、优化器、参考策略、课程进度、门控样本和代价均值。恢复时沿用检查点中的仿真后端和阶段长度，从新回合开始采样。GPU 续训需再次指定 `--device cuda:0`。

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
