# hl-agi

**让大模型看失败记录、改策略代码。关掉大模型后，留下的程序能做到什么程度？**

从 Jiayi Weng 的[《Beating Neural Nets with Code》](https://trinkle23897.github.io/beating-neural-nets/#zh-hl)和[《Learning Beyond Gradients》](https://trinkle23897.github.io/learning-beyond-gradients/)出发，逐个复刻启发式学习（Heuristic Learning，HL）实验。编程智能体在开发时根据反馈修改程序。评测时固定代码，每局独立运行，策略无需调用大语言模型。

## 普通话与英语 · 离线语音识别

[**570 行双语解码器**](experiments/asr/mini/) · [观看 30 秒演示](https://raw.githubusercontent.com/Zhuohao-Li/hl-agi/main/demos/asr/mini/HL-ASR-570.mp4)。这次从 9,796 条原始 WAV（15.43 小时）逐条重新提取特征、搜索和解码。英文 WER **10.15%**，普通话 CER **12.61%**。570 行包括 Python、Bash、注释和空行。9.36 MB 安装包单独准备模型和 Kaldi/OpenFst 工具，生成 888.5 MB 本机缓存。

[**原版 9.36 MB 双语包的早期测试**](experiments/asr/compact-scores/9.36MB/) · 逐条 WAV 独立识别，LibriSpeech test-clean 的 2,620 句英文 **WER 10.14%**，AISHELL-1 test 的 7,176 句普通话 **CER 12.61%**。文件包含模型、代码和 Kaldi/OpenFst 工具，初始化另生成 888.5 MB 双语磁盘缓存。早期实验用过每个测试集中的 390 句，结果页也列出了排除这些录音后的分数。

[**听两段原声，试试英文重排规则**](demos/asr/) · 同一个人读同一章书，重排器把错听的 `option` 改成了 `auction`，却又把原本正确的 `left` 改成了 `laughed`。调高门槛能拦住哪一次修改？离线页面会重算 1,025 条开发录音的词错误率和整句全对数。

### 99.91 MB 基线与早期实验

[99.91 MB 中英文离线包及听写命令](experiments/asr/BILINGUAL.md)使用传统 Kaldi GMM-HMM、有限状态图和手写重排规则。训练集用于估计参数，开发集用于筛选规则，识别不使用神经网络。两份完整朗读测试集的错误率如下，越低越好。

| 语料 | 录音 | 最初小包逐句 | 新版逐句 | 同人离线批量 |
| --- | ---: | ---: | ---: | ---: |
| [LibriSpeech test-clean · WER](experiments/asr/context-official-en.csv) | 2,620 | 12.56% | **9.14%** | 8.97% |
| [AISHELL-1 test · CER](experiments/asr/mmi-official-zh.csv) | 7,176 | 16.32% | **11.28%** | 10.42% |

上表逐句识别时批量提取特征，每句独立估计说话人变换。改用与 9.36 MB 包相同的[逐条 WAV 特征提取](experiments/asr/compact-scores/#逐-wav-基线)，99.91 MB 版的英文 WER 为 9.12%，普通话 CER 为 11.28%。同人离线批量允许利用后续录音估计说话人变换，不能当作实时转写成绩。

上述基线包共 99,909,910 字节，包含代码、配置和全部双语参数。另需 Python、NumPy、Kaldi 和 OpenFst 等运行环境。展开后的本机缓存约 1.66 GB，首次构图另需临时空间。

[50 MB 与 10 MB 双语实验](experiments/asr/COMPACT.md)把所需的 Kaldi 和 OpenFst 工具也装入单文件。查看[英文候选重排](experiments/asr/ENGLISH-HL.md)、[手写规则消融](experiments/asr/HL-ABLATIONS.md)和[逐条 WAV 测试记录](experiments/asr/compact-scores/README.md)，可区分开发时选用的样本和完整公开测试集。

[最初小包](experiments/asr/SMALL.md) · [短句适配与扩词](experiments/asr/ADAPTED.md) · [四轮声学更新](experiments/asr/MMI.md) · [未压缩版](experiments/asr/OFFICIAL.md) · [模型与规则对照](experiments/asr/CORPUS.md) · [仅用历史录音适配](experiments/asr/OFFICIAL.md#短会话适配)

<details>
<summary>早期小样本结果和便携版</summary>

| 公开分区抽样 | [上一版](experiments/asr/CLASSIC.md) | Kaldi SAT | 组合方案 |
| --- | ---: | ---: | ---: |
| AISHELL-1 普通话 200 句 · CER | 48.52% | 34.35% | **31.88%** |
| LibriSpeech test-clean 英文 200 句 · WER | 52.55% | 31.72% | **22.93%** |

另外各取 40 句新录音，普通话 CER **28.98%**，英文 WER **22.84%**。在原有 400 句中，如果同一人的多条录音共享声学统计，两项分别为 21.46% 和 22.10%。组合方案主要推理文件合计 885.32 MiB，运行库另计。

[传统 ASR 复现与 WAV 演示](experiments/asr/KALDI.md) · [新样本逐句结果](experiments/asr/kaldi-check.csv) · [压缩与适配对照](experiments/asr/CLASSIC.md)

[听写实验与复现](experiments/asr/DICTATION.md) · [逐句记录](experiments/asr/dictation-fresh.csv) · [便携版](experiments/asr/POCKET.md) · [口令在线学习](experiments/asr/COMMANDS.md)

早期轻量听写版的两种语言参数共 581,917 字节，连续听写仍有大量错误。个人词汇纠正可按需开启，跨说话人的收益还不稳定。另有便携版，压缩程序 6,890 字节，另需 NumPy 和语音包。

</details>

想亲自教一个口令，安装下方依赖后运行 `.venv/bin/python -m experiments.asr.serve`，再打开[本机声音词典](http://127.0.0.1:8765/)。[短词实验](experiments/asr/) 支持录音、导入文件和即时纠正，与连续语音分开计分。

## 打砖块 · 31 局全部 864 分

自写 [Planner](hl/planner.py) 在原文的 31 个开局逐局追平参考策略。只看灰度图和本局历史，规划最后一次能赶上球的移动。开发时发现最后两块砖会让球反复绕行，连续 1,200 步没有清砖才扩大击球偏移，卡在 856 分的开局因此打满。[查看单项对照实验](experiments/breakout/#最后两处失分)

本地打开 [31 局交互对照](demos/breakout.html)，点击任意一列查看各版的分数、决策次数和原始帧数。也可以直接查看 [GitHub 逐局记录](experiments/breakout/article.csv)。[逐步核对](experiments/breakout/trajectories.py)发现 Planner 在这 31 局中只有四条不同轨迹，且都在开发开局出现过。

## 机械臂与倒立摆回放

在本地打开 [demos/index.html](demos/index.html)，无需安装依赖。可切换双关节机械臂和倒立摆，选择种子、暂停、调速或拖到任意一步。回放读取[实测轨迹](demos/traces.js)，可用 `python -m demos.export` 重新生成。

![机械臂开发开局 5 的第 20 步。基线距目标 27.37 厘米，改进版距目标 0.35 厘米。](demos/preview.svg)

机械臂的开发开局 5，目标几乎在伸直的手臂正后方。朝目标拉，力矩太小。改成先算关节该转到哪里、再提前制动，第 20 步时指尖到红圈的距离由 27.37 cm 缩短到 0.35 cm。[查看轨迹和推导](experiments/reacher/)

## 自写策略与实测结果

| 任务 | 根据反馈做了什么 | 评测结果 |
| --- | --- | --- |
| [Atari 打砖块](experiments/breakout/) | 估算离墙速度和板宽，规划可达落点 | 31 局均分 **35.35 → 405.39 → 424.13 → 570.94 → 837.68 → 864** |
| [倒立摆](experiments/pendulum/) | 发现杆几乎竖直时车还在漂移，加入位置和速度反馈 | EnvPool 256 局均分 **214.07 → 1,000**，全部追平原版 |
| [双关节机械臂](experiments/reacher/) | 从朝目标施力改成规划两关节的角度与制动时机 | EnvPool 256 局均分 **−6.0612 → −3.4829**，原版 −3.2896，越高越好 |
| [CIFAR-100 图片分类](experiments/cifar/) | 从颜色分块出发，加入轮廓、颜色分布和纹理，使用岭回归 | 开发集 Top-1 **11.44% → 31.86%**。最终版独立测试 **33.33%**，原文 1.62 MB 版本为 72.07% |

控制任务按相同开局逐局比较，包含提前失败的回合。默认快速实验使用 Gymnasium。它与 EnvPool 的伪随机初态不同，表中后两项控制任务使用[同一 EnvPool 初态下的三方对照](experiments/mujoco/aligned.csv)。

## 复跑与核验

| 入口 | 实际执行的工作 | 本机结果 |
| --- | --- | --- |
| [机械手转笔](experiments/pen/) | 运行两份 365 字节原版策略，标准笔、粗笔、调整手势后的粗笔各 128 次 | 成功 111、113、118 次。与博客视频的 1,024 个开局不同 |
| [MuJoCo 11 项](experiments/mujoco/) | 用 EnvPool 重跑已发布的控制器 | 2,816 局中 1,395 局的回报、步数和终局标签均与记录完全一致 |
| [ImageNet-1K](experiments/imagenet/) | 对齐两版预测，按 50,000 张验证图分别重算 | Top-1 从 59.296% 到 65.994%，其中 6,109 张改对，2,760 张改错 |
| [19×19 围棋](experiments/go/) | 核对 6,144 局档案，逐手重放、提子并数子 | 6,044 局完赛分差全部吻合，96 局部分棋谱，4 局无棋谱 |

ImageNet 和围棋目前核验的是[作者发布的记录](https://github.com/Trinkle23897/beating-neural-nets)，尚未重新训练分类器或棋手。另见原文引用的 [Unitree 转笔环境推文](https://x.com/UnitreeRobotics/status/2137506962111955271)和 [Dmitry 的推文](https://x.com/DmitryRybin1/status/2136751578006909082)。

## 在本机复现

在仓库根目录用 [uv](https://docs.astral.sh/uv/) 和 Python 3.12 运行。开发集使用 8 个固定开局，逐局结果写入 `runs/`。

```sh
uv sync --locked
.venv/bin/python -m hl pendulum
.venv/bin/python -m hl reacher
.venv/bin/python -m hl breakout --jobs 4
.venv/bin/python -m hl.trace breakout chase --index 0
```

加 `--split article` 使用原文种子范围。以下命令运行自写策略并检查 31 局是否全部自然结束且达到 864 分。

```sh
.venv/bin/python -m hl breakout --split article --policies planner --jobs 4
.venv/bin/python experiments/breakout/verify.py runs/breakout-article.csv --policy planner
```

需要对照上游策略时，安装可选依赖再运行。

```sh
uv sync --locked --extra reference
.venv/bin/python -m hl breakout --split article --policies chase landing precision edge narrow planner reference --jobs 4
.venv/bin/python -m experiments.mujoco.aligned > runs/aligned.csv
```

以下命令首次运行会下载并校验公开记录，无需 ImageNet 图片或围棋引擎。尝试自己的图片请看 [CIFAR-100 分类演示](experiments/cifar/)，转笔使用[独立的 MuJoCo 环境](experiments/pen/)。

```sh
.venv/bin/python experiments/go/demo.py --ply 140
.venv/bin/python experiments/go/demo.py --verify-all
.venv/bin/python experiments/imagenet/verify.py
```

## 如何继续一轮 HL

1. **复现失败**。例如查看 `runs/breakout-chase-dev-0.csv` 的第 437 到 443 步。球撞墙折返时，挡板还停在墙边。
2. **修改代码**。保留原策略，给新版本写一条能重现该现象的[回归测试](tests/test_landing.py)。策略只读公开观测与步数，可以记住本局历史。把新策略注册到 [TASKS](hl/benchmark.py)。
3. **比较同一批开局**。运行 `.venv/bin/python -m hl breakout --policies chase landing`。输出的胜、平、负和平均分差均相对第一个策略，不能只挑最佳局。
4. **冻结后再评测**。记录改动依据、开发集和正式成绩、仍失败的案例。更换数据、开局、后端或动作规则时单独报告。

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```
