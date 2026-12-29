# MuJoCo 实测 · EnvPool 的 11 个控制器

按照[博客附录 A.4](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-mujoco)，分别运行 EnvPool 1.4.0 自带的 11 个 v5 控制器。每项重置 256 次，种子从 60,040,000 到 60,040,255，统计包括提前失败的全部回合。这组实验只重跑已发布的启发式策略，未训练控制器或重测神经网络。

从仓库根目录运行，使用 Python 3.12 和锁定的依赖。

```sh
uv sync --locked --extra reference
mkdir -p runs
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python experiments/mujoco/replay.py > runs/mujoco.csv
```

首次运行会下载一份约 148 KiB 的[原始回合记录](https://github.com/Trinkle23897/beating-neural-nets/blob/e474aa969ba603e232554e2f2ac97b1f5824fb5d/results/mujoco-episodes.csv)，校验 SHA-256 后保存在 `.cache/mujoco/`。之后可离线复跑。每批同步运行 32 个环境，模拟线程数设为 2。

## 如何看结果

[summary.csv](summary.csv) 保存了本次测量。每一行比较同一任务、同一组种子下的结果。

- `exact` 统计回报、步数、终局标签三者都与作者记录完全一致的局数。回报在四舍五入前比较，不设容差。
- `same_steps` 和 `same_outcome` 分别统计步数和终局标签相同的局数。
- `reference` 是从作者记录重算的平均回报，`measured` 是本机跑出的均值，`delta` 是实测减去原值。三列分别保留六位小数。

## 本次复跑

在 macOS 26.4 arm64、Python 3.12.13、NumPy 2.2.6（Accelerate）上，2,816 局中有 **1,395 局逐项一致**，2,801 局步数相同，2,796 局终局标签相同。Humanoid、InvertedPendulum、Reacher、Swimmer 四项均为 256/256。Hopper 的两列均值显示相同，逐局完全一致的只有 64 局。

Ant 的均值偏差最大，实测 6,496.48，原值 6,572.79。抽查最前面的 32 个种子，直接调用 EnvPool 的 `Ant().evaluate(...)` 与本脚本逐局一致。第一个种子 60,040,000 的两个本机结果均为 6,704.15，原记录为 6,331.86。

原文使用 Linux x86-64，还专门禁用了 NumPy 的 AVX-512 指令。本机是 ARM，无法照搬这个开关。浮点运算的差异可能随仿真步数累积，当前对照未隔离具体原因。

## 让自写策略与原版从相同状态出发

用 Gymnasium 和 EnvPool 各重置一次，即使指定同一个种子，在倒立摆和 Reacher 两项的 512 个起点，初始观测也全部不同。因此重新用 **EnvPool** 对齐评测。每个种子分别初始化三次，先检查基线、改进版、上游版的初始观测完全一致，再比较回报。策略只看到观测与步数，每局独立维护状态。

| 任务 | 本地基线 | 本地改进版 | EnvPool 原版 | 改进版对原版胜 / 平 / 负 |
| --- | ---: | ---: | ---: | ---: |
| 倒立摆 | Tilt 214.0742 | Balance 1,000 | 1,000 | 0 / 256 / 0 |
| 双关节机械臂 | Reach −6.0612 | Steer −3.4829 | −3.2896 | 1 / 0 / 255 |

在两个任务上，改进版分别在 256 个开局中全部优于自己的基线。机械臂对原版还有约 0.1932 的平均回报差距。唯一反超的是种子 60,040,090，Steer 得 −1.6463，原版得 −1.6533。

[逐局结果](aligned.csv)中的 `gym_initial_max_abs_diff` 是同一数字种子下两种后端初始观测逐元素差值的最大绝对值。装好上面的可选依赖后，从仓库根目录执行以下命令。

```sh
mkdir -p runs
.venv/bin/python -m experiments.mujoco.aligned > runs/aligned.csv
```
