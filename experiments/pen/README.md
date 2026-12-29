# Unitree 机械手转笔

复跑[博客附录](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-unitree)的两份 365 字节策略。机械手只在笔下落前获得一次带噪声的观测，据此选择从哪一个动作开始，然后循环执行 8 个手势。每个手势控制 22 个关节，持续 120 毫秒。

固定手腕，每次从同一组种子生成随机落笔。通过条件是手碰到笔、60 秒内笔不触地、累计至少 10 个有效圈。反向旋转会抵消正向旋转，笔接近竖直时旋转计分很少。模拟器报警也算失败。

## 配对结果

在 macOS 26.4 arm64、Python 3.12.13 上用 CPU 重跑了上游公开的 128 个开局，种子从 845230 到 845357。博客视频用的是另一组 1,024 个开局。两份策略都来自上游，本次没有重新搜索手势。

| [逐局数据](paired.csv) | 笔直径 | 手势 | 本机成功率 | 平均有效圈数 | 博客视频成功率 |
| --- | --- | --- | --- | --- | --- |
| `standard` | 16 mm | 原始 | 111/128（86.72%） | 26.70 | 913/1,024（89.2%） |
| `thick` | 17.6 mm | 原始 | 113/128（88.28%） | 27.33 | 869/1,024（84.9%） |
| `adjusted` | 17.6 mm | 调整后 | 118/128（92.19%） | 28.59 | 923/1,024（90.1%） |

对同一支粗笔，调整手势后有 10 个开局从失败转为成功，另有 5 个从成功转为失败，净增 5 次成功。只把笔加粗时，本次多成功了 2 次，和博客中成功率下降的方向不同。样本有限，不能据此断定粗笔更容易转。

CSV 每行对应同一个开局。`_pass` 用 1 表示成功、0 表示失败。`_turns` 取上游评测器打印的有效圈数（精度为 0.01 圈），均值包含失败样本。

## 从仓库根目录运行

单独建环境，因为这里的 MuJoCo 版本和主项目不同。无需 GPU、训练数据或 Git LFS。

```sh
uv venv --python 3.12 .cache/pen-venv
uv pip install --python .cache/pen-venv/bin/python numpy==2.2.6 mujoco==3.15.0
.cache/pen-venv/bin/python experiments/pen/prepare.py
.cache/pen-venv/bin/python experiments/pen/run.py
```

准备脚本从[固定版本的上游目录](https://github.com/Trinkle23897/beating-neural-nets/tree/e474aa969ba603e232554e2f2ac97b1f5824fb5d/unitree)下载 `eval.py`、`365b.py`、`365b-thick.py` 和 `scene.npz` 到 `.cache/pen/`。下载后和运行前均校验 SHA-256。运行脚本会执行这些上游 Python 文件，评测过程无需联网。场景来源见上游的[项目和机器人许可](https://github.com/Trinkle23897/beating-neural-nets/tree/e474aa969ba603e232554e2f2ac97b1f5824fb5d/unitree/licenses)。

默认并行 4 个进程，输出 `.cache/pen/paired.csv`。用 `--jobs 1` 串行运行，或用 `--seed 0 --trials 2` 快速试跑。只做离线单元测试时，用 Python 3.12 标准库即可。

```sh
.cache/pen-venv/bin/python -m unittest discover -s experiments/pen
```
