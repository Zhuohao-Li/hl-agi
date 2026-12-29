# Breakout · 从追球到 31 局全满分

自写 [Planner](../../hl/planner.py) 在[原文](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-atari)的 **31 个开局逐局得到 864 分**。全部自然结束，耗时 25,330 至 38,560 个原始帧。六版自写策略在未安装 EnvPool 的环境中运行。第七版是单独安装 EnvPool 1.4.0 后运行的参考策略。

本地打开 [demos/breakout.html](../../demos/breakout.html)，点击任意一列查看各版得分、决策次数和原始帧数。下图选中等待 1 帧的开局。

![7 版策略在 31 个开局上的得分，等待 1 帧时 Narrow 得 807，Planner 和参考策略均得 864](../../demos/breakout-preview.png)

| 策略 | [开发 8 局均分](dev.csv) | [原文 31 局均分](article.csv) | 最低 / 最高 | 满分局数 |
| --- | ---: | ---: | ---: | ---: |
| [Chase](../../hl/chase.py) · 追球 | 35.00 | 35.35 | 24 / 50 | 0 |
| [Landing](../../hl/landing.py) · 预测落点 | 404.50 | 405.39 | 377 / 419 | 0 |
| [Precision](../../hl/precision.py) · 控制最后一步 | 423.75 | 424.13 | 412 / 428 | 0 |
| [Edge](../../hl/edge.py) · 估计离墙球速 | 565.50 | 570.94 | 397 / 864 | 8 |
| [Narrow](../../hl/narrow.py) · 按挡板宽度调整容差 | 838.25 | 837.68 | 807 / 864 | 8 |
| [Planner](../../hl/planner.py) · 规划可达的击球点 | **864.00** | **864.00** | **864 / 864** | **31** |
| [EnvPool 参考策略](../../hl/breakout.py) | 未跑 | 864.00 | 864 / 864 | 31 |

## 先复跑最终策略

仓库根目录，Python 3.12。第一条评测命令在 ALE 中独立运行 31 局。第二条只用标准库检查实际生成的 CSV，核对种子、开局等待、分数、决策次数、帧数与终局状态。

```sh
uv sync --locked
.venv/bin/python -m hl breakout --split article --policies planner --jobs 4
.venv/bin/python experiments/breakout/verify.py runs/breakout-article.csv --policy planner
```

本机输出为 `planner: 31/31 at 864, mean=864, frames=25330..38560`。也可以把路径换成 `experiments/breakout/article.csv`，只检查仓库内的 [217 条正式记录](article.csv)。离线检查只确认记录符合验收条件，验证程序表现需要重跑环境。

## 如何根据失败改策略

开发时让智能体读轨迹、定位失败、修改代码并重跑。正式评测时冻结代码，每局重新创建策略。每个动作只依赖四张 84×84 灰度图、步数和本局历史。奖励和生命数供开发时分析。没有按种子或开局选择动作，也没有保存动作脚本。

1. **球已经离墙，挡板还停在墙边。** 开发开局 0 的 Chase 在第 437 至 439 步看到横坐标从 4.83 经 5.80 到 9.80，挡板仍在 8。第 443 步丢命。Landing 用连续下降的球估计速度，将外推的坐标沿墙折回，并补偿上条指令的延迟。
2. **追到球下方仍会漏接。** 同一开局中，Landing 在第 504 步看到球横坐标约 17.4，仍在快速左移，挡板停在 19。Precision 据剩余时间缩小容差，并在长时间没有清砖时才尝试偏移。
3. **两次观测之间可能已经撞墙。** 撞墙前后的横向运动互相抵消，低估了下一步的速度。Edge 恢复快速离墙时的横向速度，保护末段修正。它首次在 8 个正式开局打满，但等待 3 帧的开局从 412 降至 397，平均分掩盖了退步。
4. **窄板能留给偏移的空间更小。** Narrow 在球即将滑出板边时提前移动，遇到快速下降的球延后改变击球角度。与 Edge 相比，正式开局 23 胜、8 平、0 负。
5. **挡板一次移得比自身还宽。** Planner 在 Precision 的基础上另写高速下降段。先按[亮度质心](../../hl/optics.py)估计球心，将灰度图位置换算为 160×210 屏幕坐标。估算离接触还剩多少原始帧，扣除响应延迟，枚举完整移动和最后不足四帧的部分移动。选取最接近目标的可达位置，每步重新规划，直到下一条指令已经赶不上碰撞。

### 位移参数怎么来的

运行 `.venv/bin/python -m experiments.breakout.calibrate`。在首次发球前发出一次左移和两次等待，挡板左边缘从 99 移到 87，再到 76。四帧后只完成约半次移动。连续测量左右移动后，以每次 22.85 屏幕像素、1.7 帧有效延迟近似。右墙处反向两次仍停在 144，第三次才回到 126，因此策略按指令历史追踪位置，并将显示位置裁剪到墙内。这些是开发观测得到的近似值。

### 最后两处失分

[单项对照实验](ablation.py)每次只撤掉一条规则，其余部分和正式版一致。[完整记录](ablation.csv)中的步号从 0 开始。

| 开发开局 | 单独改变的规则 | 结果 | 恢复规则后 |
| --- | --- | --- | --- |
| 3 | 移动时也测板宽，拖影会把 12 像素的窄板误读为 16 | 854 分，5,964 次决策 | 只在上一条指令未移动时测宽，864 分 |
| 0 | 将击球偏移限制在 ±6 像素 | 第 7,456 步得到最后一次奖励，856 分，耗尽 108,000 帧 | 连续 1,200 步未清砖时允许偏移 7.5 像素，第 9,384 步拿到 864 分 |

## 为什么 31 个开局仅有四条轨迹

[正式开局](https://github.com/Trinkle23897/beating-neural-nets/blob/e474aa969ba603e232554e2f2ac97b1f5824fb5d/results/atari-openings.csv)等待 k = 0 到 30 个原始帧，种子为 743519 + 43k。开发时种子和等待帧数均为 0 到 7。[评测环境](../../hl/breakout.py)关闭粘滞动作，不自动发球，每四帧决策一次，等待帧计入 108,000 帧上限。动作 0、1、2、3 分别为不动、发球、右移、左移。

[轨迹核对程序](trajectories.py)实跑 8 个开发开局和 31 个正式开局，逐步对完整观测、动作和奖励计算摘要。Planner 的 39 局总共得到 **4 个不同摘要**。等待帧数除以 4 的余数相同，轨迹就相同。两组种子虽然不同，正式评测覆盖的四条轨迹在开发阶段都见过。复现结果只适用于这套固定协议，无法据此推断随机粘滞动作下的成绩。

```sh
.venv/bin/python -m experiments.breakout.trajectories --jobs 4
.venv/bin/python -m experiments.breakout.ablation
.venv/bin/python -m hl.trace breakout chase --index 0
.venv/bin/python -m hl.trace breakout planner --index 3
```

## 复跑全部对照

省略策略名默认运行六版自写策略。下列最后两行加入可选的 EnvPool 参考策略。修改已归档的正式记录后，可用 `python -m demos.export_breakout` 刷新离线数据。

```sh
.venv/bin/python -m hl breakout --jobs 4
.venv/bin/python -m hl breakout --split article --jobs 4
uv sync --locked --extra reference
.venv/bin/python -m hl breakout --split article --policies chase landing precision edge narrow planner reference --jobs 4
```
