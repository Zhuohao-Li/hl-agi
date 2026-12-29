# Reacher · 两节机械臂如何够到身后的目标

[原文的 MuJoCo 实验](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-mujoco)只允许策略使用公开观测和步数。这里在 Gymnasium 的 `Reacher-v5` 上从零实现[两版策略](../../hl/reacher.py)，每局 50 步。回报同时扣除指尖到目标的距离和动作的平方和，越接近 0 越好。即使使用同样的种子，Gymnasium 与原文的 EnvPool 也可能生成不同的初始状态。

## 一次失效如何改变代码

`Reach` 把指尖到目标的向量当作拉力，通过力臂计算两个关节的力矩，再按角速度增加阻尼。当目标在手臂正后方时，拉力虽然大，力矩却很小。开发种子 5 就遇到了这个问题。下表是发出每一步动作前测得的距离，单位为厘米。

| 策略 | 第 0 步 | 第 10 步 | 第 20 步 | 第 49 步 |
| --- | ---: | ---: | ---: | ---: |
| Reach | 39.30 | 38.56 | 27.37 | 2.07 |
| Steer | 39.30 | 28.03 | 0.35 | < 0.01 |

`Steer` 先用余弦定理算出两种肘部弯曲方向，选关节转动更少的一种。再估算应该花多少步到达，兼顾动作耗费和等待代价。每步根据实际角度和速度重新计算加速或制动力矩。这样即使目标与手臂共线，也能主动弯肘。

这些常数来自开发时的公开观测。根据关节角和指尖位置反推，两节臂长约为 10 cm 和 11 cm。在肩关节施加 0.1 的控制量，一步后角速度约增加 0.396 rad/s。停止施力后，每步约保留 98% 的角速度。这个近似忽略了关节间的耦合，靠逐步反馈修正误差。

## 复跑开发集

从仓库根目录运行。种子 0 至 7 用于开发和回归测试。两版平均回报分别为 **−7.407445** 和 **−4.104285**，8 局全部改善。正式评测使用单独的 256 个种子，见根目录的实验记录。

```sh
uv run --locked python - <<'PY'
from math import hypot
from statistics import mean

from hl.core import Start, evaluate
from hl.reacher import Reach, Steer, make_env

for policy in (Reach, Steer):
    scores = []
    for seed in range(8):
        history = []
        run = evaluate(make_env, policy, Start(seed), history.append)
        scores.append(run.score)
        if seed == 5:
            cm = [100 * hypot(*history[i].observation[8:]) for i in (0, 10, 20, 49)]
            print(policy.__name__, [round(x, 2) for x in cm])
    print(policy.__name__, round(mean(scores), 6))
PY
```

还有一种失败情况。受肘关节角度限制，靠近转轴中心的目标无法精确触及。`Steer` 将期望弯角限制在约 3 弧度，尽量靠近目标。

## 冻结版本的配对评测

| 样本 | Reach 平均回报 | Steer 平均回报 | 改善 / 持平 / 退化 |
| --- | ---: | ---: | ---: |
| [开发 8 局](dev.csv) | −7.4074 | −4.1043 | 8 / 0 / 0 |
| [原文种子 256 局](article.csv) | −5.8865 | −3.3807 | 256 / 0 / 0 |

```sh
.venv/bin/python -m hl reacher
.venv/bin/python -m hl reacher --split article
```
