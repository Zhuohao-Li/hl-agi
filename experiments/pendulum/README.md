# 倒立摆 · 杆还直着，小车为什么撞墙了？

在 Gymnasium 的 `InvertedPendulum-v5` 里，每步只能看到车的位置、杆的倾角和这两个量的变化速度。[策略](../../hl/pendulum.py)每次返回一个水平推力。每局最多 1,000 步。

## 从轨迹改代码

第一版 `Tilt` 只根据杆的倾角施力。开发种子 0 的第 195 步，杆的倾角只有约 0.002 弧度，小车却已经偏离中心 0.708 米，而且还在向右移动。按从零开始的步号，第 233 步执行后失稳，234 次动作获得 233 分。仅加入角速度反馈，8 局得分为 245、196、227、225、211、203、229、195，依然没有一局撑到上限。

第二版 `Balance` 同时考虑小车偏离中心的距离和运动趋势。车往右漂时，先轻推它向右，让杆往左倾，再用原来的扶杆规则把车带回中心。在同一开局下，小车距中心最远约 0.016 米。[回归测试](../../tests/test_pendulum.py)保留了第一版失稳与第二版回中的样例。

| 配对样本 | Tilt 平均回报 | Balance 平均回报 | 改善 / 持平 / 退化 |
| --- | ---: | ---: | ---: |
| [开发 8 局](dev.csv) | 214.625 | 1,000 | 8 / 0 / 0 |
| [原文种子 256 局](article.csv) | 213.9375 | 1,000 | 256 / 0 / 0 |

采用[博客附录](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-mujoco)的种子范围。Gymnasium 与 EnvPool 的种子相同并不保证初态相同。另见 [EnvPool 参考策略复跑](../mujoco/)。

在根目录运行。两条命令将原始回合写到 `runs/`，不会修改已提交的记录。

```sh
uv sync --locked
.venv/bin/python -m hl pendulum
.venv/bin/python -m hl pendulum --split article
```

运行 `.venv/bin/python -m hl.trace pendulum tilt --index 0`，打开 `runs/pendulum-tilt-dev-0.csv` 即可查看逐步反馈。每一行记录动作前的状态、发出的控制量及本步获得的奖励。失稳那一步的奖励为 0。
