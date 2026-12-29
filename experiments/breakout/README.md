# Breakout · 从追球到预测落点

[原文的 31 种开局](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-atari)使用同一套 ALE 环境和评测器。下面前三行是本仓库写的策略，末行是直接调用 EnvPool 1.4.0 的已发布策略。

| 策略 | [开发 8 局均分](dev.csv) | [原文 31 局均分](article.csv) | 原文开局最低 / 最高 |
| --- | ---: | ---: | ---: |
| [Chase](../../hl/chase.py) · 追球 | 35.00 | 35.35 | 24 / 50 |
| [Landing](../../hl/landing.py) · 预测落点 | 404.50 | 405.39 | 377 / 419 |
| [Precision](../../hl/precision.py) · 控制最后一步 | 423.75 | 424.13 | 412 / 428 |
| [EnvPool 参考策略](../../hl/breakout.py) | 未跑 | 864.00 | 864 / 864 |

每次改进在 31 个开局上都比前一版得分高。各策略得分按开局等待帧数呈四步周期。这里的种子没有重叠，但开局不一定提供独立挑战。这组结果衡量的是固定协议下的表现，无法说明随机粘滞动作下的泛化能力。

## 复跑

在仓库根目录用 Python 3.12 执行。默认只比较三版自写策略。要加上原文策略才需要安装 `reference`。

```sh
uv sync --locked
.venv/bin/python -m hl breakout
.venv/bin/python -m hl.trace breakout chase --index 0
uv sync --locked --extra reference
.venv/bin/python -m hl breakout --split article --policies chase landing precision reference --jobs 4
```

开发开局的种子和等待帧数都取 0 到 7。正式评测按[逐局记录](https://github.com/Trinkle23897/beating-neural-nets/blob/e474aa969ba603e232554e2f2ac97b1f5824fb5d/results/atari-openings.csv)取等待帧数 k = 0 到 30，种子 743519 + 43k。关闭粘滞动作，不自动发球，开局等待计入 108,000 帧限额。每四帧决策一次，只接收四张 84×84 灰度图和步数。每局重新创建策略。观测之外的生命数只写入评测记录。

## 两次改动的依据

1. 打开 `runs/breakout-chase-dev-0.csv`。第 437 到 439 步，球的横坐标从 4.83 经 5.80 到 9.80，已经撞墙折返，板仍然停在 8。第 443 步生命数从 5 降到 4。第二版用连续下降的球估计速度，把外推的坐标沿墙折回场内，并补偿上一条指令引起的延迟移动。[测试](../../tests/test_landing.py)要求策略在球还靠近左墙时提前向右。
2. 同样运行 `.venv/bin/python -m hl.trace breakout landing`。第 504 步，球横坐标约 17.4，还在快速左移，挡板停在 19。等到下一步才动已来不及。第三版在球靠近挡板时缩小容差，并在最后一段下降中只在长时间没有清砖进展时改变击球偏移。[测试](../../tests/test_precision.py)覆盖了这两种情况。

剩余问题见 `.venv/bin/python -m hl.trace breakout precision`。第 2879 步，球和挡板都在 41.5，球向左下方快速运动。策略仍等到第 2880 步才向左，第 2882 步丢掉最后一条命，最终 428 分。下一次改动可以从窄板下的提前量入手。轨迹里 0、1、2、3 分别表示不动、发球、右移、左移。
