# 用传统 GMM-HMM 做普通话和英文听写

这次优先优化识别率。用 Kaldi 的传统训练步骤估计高斯、决策树和说话人变换，再根据开发集的错误改词典、搜索和候选合并规则。两种语言均不使用神经网络。开发时允许看开发集参考文本，推理时只读录音、模型和词表。所有分数都是累计编辑次数除以累计参考字词数，越低越好。

## 同样的录音，分开看两种用法

[第一批](kaldi-holdout.csv)和[第二批](kaldi-fresh.csv)各含普通话 100 句、英文 100 句，已用于[上一版](CLASSIC.md)的比较。每批分别有 20 位普通话说话人、40 位英语说话人。以下各行都包含 2,908 个参考汉字和 4,086 个参考英文词。

| 方法 | 普通话 CER | 英文 WER |
| --- | ---: | ---: |
| 上一版单句适配，英文另加官方语言模型 | 1,411 · 48.52% | 2,147 · 52.55% |
| Kaldi SAT，每次独立处理一条录音 | 999 · 34.35% | 1,296 · 31.72% |
| 加入组合规则，每次独立处理一条录音 | **927 · 31.88%** | **937 · 22.93%** |
| Kaldi SAT，同一说话人共享声学统计 | 703 · 24.17% | 1,247 · 30.52% |
| 加入组合规则，同一说话人共享声学统计 | **624 · 21.46%** | **903 · 22.10%** |

单条 WAV 演示对应[第一批独立处理](kaldi-holdout-isolated.csv)和[第二批独立处理](kaldi-fresh-isolated.csv)。共享版按[真实说话人](kaldi_groups.py)分组，同一批内一起估计均值和 fMLLR 特征变换，可使用同一人的后续语音。它是离线批处理，不等价于实时在线识别。两种用法都没有向解码器提供正确转写或逐句反馈。

逐句与上一版对比，独立处理时普通话有 144 句改善、18 句持平、38 句变差，英文有 177 句改善、16 句持平、7 句变差。

## 另取 80 条录音验证

[独立验证集](kaldi-check.csv)在两种语言各自的测试分区等距选出 40 条新录音，每条单独估计变换。固定编号和规则后再评分。[取样程序](kaldi_checkset.py)校验所有编号和 PCM 音频，未与训练缓存和此前 540 条评测音频重复。逐句转写也未与本地两份训练文本完全重合。说话人可能与旧样本相同。

| 新样本 | SAT | 组合演示 `ensemble` | 少错 |
| --- | ---: | ---: | ---: |
| 普通话 590 字 | 190 · 32.20% | **171 · 28.98%** | 19 字 |
| 英文 867 词 | 278 · 32.06% | **198 · 22.84%** | 80 词 |

这批普通话上，长短语规则 `hl` 得到 169 个错字，较组合演示少 2 个。保留预先选定的演示方案，避免按验证结果改选。

## 为什么与论文仍有差距

| 来源 | 训练语音 | 语言模型和评测 |
| --- | --- | --- |
| [AISHELL-1 表 5](https://arxiv.org/pdf/1709.05522#page=4) | 约 150 小时 | GMM、MLLT、SAT、三元语言模型，测试集 CER 12.23% |
| 本地普通话 | 3,309 句，182 人，约 4.06 小时 | 119,738 句训练文本，4,210 个可发音汉字，另建词组图 |
| [LibriSpeech 表 3](https://danielpovey.com/files/2015_icassp_librispeech.pdf#page=4) | 960 小时 | GMM-SAT 和完整四元表重排，test-clean WER 8.04% |
| 本地英文 | 838 句，16 人，约 3 小时 | 28,413 句训练文本，33,683 个可发音词，另用官方裁剪三元表与外部 VoxForge GMM |

两篇论文给出的是整套系统在完整测试集上的结果。这里复用了传统算法与上游训练脚本，训练规模、词典、建树配置、外部数据和评测样本均有区别。每个本地 SAT 模型最终有 10,008 个高斯分量。VoxForge 有自己的训练语料和词表，不能把英文组合系统描述为仅使用了 3 小时语音。未使用来源可能包含 LibriSpeech 测试录音的外部对齐器。

## 从错误记录到规则

1. **声学上下文。** [训练脚本](kaldi_train.sh)在单音素对齐后训练三音素，拼接相邻帧做 LDA 和 MLLT，再做 fMLLR 对齐和 SAT。普通话保留声调韵母与基频特征。固定自建三元表后，单音素、三音素、LDA + MLLT、SAT 的开发集错字依次为 125、122、102、98，英文错词依次为 332、227、210、171。
2. **普通话同音字。** [字表](kaldi_lm.py)保留低频组合。[词组表](kaldi_words.py)根据训练文本中的频率和左右上下文提出 2 到 4 字词，动态规划分词后保留 14,926 个词组。两张图共用相同的音素编号。先把词组拆回汉字，再与字级识别结果做[带缺口的对齐投票](kaldi_vote.py)。直接用完整字表搜索、词组搜索、字级候选重排的逆声学权重分别为 12、15、12，第三路每字插入代价为 −0.5。等票优先最早的候选。这是演示的普通话 `ensemble`。
3. **普通话长短语。** [另一条规则](kaldi_context.py)分别取词组图和字级重排图的前 50 个候选。扣除各自最优路径成本后，按每个位置覆盖的最长训练文本片段奖励，片段长度 2 到 6，奖励为 0.25 ×（长度 − 1）。开发集只错 85 字，但共享统计的两批合计错 650 字，弱于投票的 624 字。单句独立处理时，简单的字级重排共错 920 字，比投票少 7 字。
4. **英文候选不足。** 先用 [OpenSLR 11](https://www.openslr.org/11/) 的 `3-gram.pruned.3e-7` 构图，再用 `3-gram.pruned.1e-7` [重排](kaldi_large.py)。仅保留当前词典内的词，保留原回退分数，筛词后不重新归一化。早期小图重排共错 1,092 词，直接用官方表搜索错 1,053 词，再用较大表和最小风险解码错 990 词。
5. **英文互补。** [另一套公开的非神经 GMM](https://github.com/alumae/kaldi-gstreamer-server/tree/daafb0bb6490c6775ac263871d52bab9d8ef4ea6/test/models/english/voxforge/tri2b_mmi_b0.05)使用独立词表。[先统一词 ID 和录音 ID](kaldi_fusion.py)，再按 0.4 和 0.6 混合两张候选图的后验概率，按最小贝叶斯风险输出词序列。两路逆声学权重分别为 12 和 9，温度均为 1。此为英文 `ensemble`。额外做[一轮 VoxForge 说话人适配](kaldi_vox_adapt.py)后，共享统计下从 903 错变成 921 错，未加入演示组合。

[开发集](kaldi-dev.csv)为训练缓存中整人留出的 S0723、460 各前 12 句，分别 188 字、501 词。开发说话人也从本地训练文本中排除。[权重试验](kaldi-grid.csv)每张图 9 项，温度为零表示单最优路径。每种语言只有一位开发说话人，排序波动很大。旧样本已多次比较，存在选择偏差。按录音做去重，不保证所有文本都从未出现过。

### 逐句表中的列

- `sat` 是自建三元表下的 SAT，`rescored` 是同一批候选的语言模型重排，`words` 和 `vox` 分别是普通话词组图与英文 VoxForge。
- `tuned` 是开发集选出的单路参数，`vote` 是前三路调整参数后的对齐投票，`direct` 是把更丰富的语言模型用于第一遍搜索，`direct_vote` 用它替换原小图参与投票。
- `hl` 对应演示的长短语或小图英文概率融合。`large`、`large_fused`、`adapt_fused` 是英文大表重排、两模型融合、再额外适配 VoxForge。演示 `ensemble` 对应普通话 `direct_vote`、英文 `large_fused`。
- 每格是这条录音的编辑次数。空白表示该语言不适用。无预测的录音按全句删除计算，未登录标记保留为一个错误候选。

## 本机听写

从仓库根目录运行。首次使用先按下节准备环境和模型。输入为单声道 16 kHz、16 位 PCM WAV。识别只输出文字，临时音频链接、特征和候选图在命令结束后清理。

```sh
.venv/bin/python -m experiments.asr.kaldi_listen zh .cache/asr/holdout/zh-0017.wav --lm ensemble
.venv/bin/python -m experiments.asr.kaldi_listen en .cache/asr/holdout/en-0006.wav --lm ensemble
.venv/bin/python -m experiments.asr.kaldi_size
```

本机运行这两个例子，普通话完整识别「成交量环比大幅增加」，英文 17 词全对，包括上一版错过的 “a harassing day”。这是两个可重放的例子，整体准确度见上表。

## 体积与依赖

[体积统计](kaldi_size.py)按实际文件字节计，跟随模型符号链接。两种语言的组合推理主要文件共 **928,324,324 B（885.32 MiB）**。这里单独统计本地 SAT 文件、解码图、重排用的两份 G.fst 和词表、VoxForge 的四个文件。同一词表出现在多处时逐份计数。

| 语言 | SAT 文件 | 解码图目录 | 重排数据 | VoxForge | 小计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通话 | 7,057,917 | 408,180,457 | 27,742,938 | 0 | 422.46 MiB |
| 英文 | 7,153,495 | 288,331,507 | 81,329,068 | 108,528,942 | 462.86 MiB |

另需 Python、共享项目模块、Kaldi 和 OpenFst 程序、上游脚本及配置。语料、训练中间件和这些推理文件留在本机缓存。当前没有对这套方案做体积压缩。

## 从头复现

在仓库根目录使用 Python 3.12、uv、micromamba、Bash、Perl、curl 和 afconvert 或 FFmpeg。以下为 Apple Silicon 上用过的 CPU 配置。官方上游 [Kaldi 脚本版本](https://github.com/kaldi-asr/kaldi/tree/e02e35f0254bb033fab73d1df99fc34123e31d56)和归档摘要固定在 [kaldi_setup.py](kaldi_setup.py)。首次需要网络获取语料、词典、脚本和 VoxForge 文件。下载来源及许可见[语料说明](SPEECH.md#从公开语料复现)和各模块文件头。先准备缓存，无需先训练便携版。

```sh
uv sync --locked --inexact
mkdir -p .cache/kaldi
micromamba create --no-rc -y -p "$PWD/.cache/kaldi/env" --override-channels -c conda-forge \
  kaldi=5.5.1172 openfst=1.8.4 gawk coreutils sed bash
.venv/bin/python -m experiments.asr.pronounce
.venv/bin/python -m experiments.asr.libri_train
uv run --no-project --python 3.12 --with pyarrow==27.0.0 python -m experiments.asr.aishell_train
uv run --no-project --python 3.12 --with pyarrow==27.0.0 python -m experiments.asr.mandarin_text
uv run --no-project --python 3.12 --with pyarrow==19.0.1 python -m experiments.asr.english_text
for dataset in sentences confirmation holdout fresh
do
  .venv/bin/python -m "experiments.asr.$dataset"
done
```

[运行脚本](kaldi_benchmark.sh)按阶段调用本仓库的 Python 模块。训练时只使用 train，最后一个阶段是 SAT。训练命令相同且有完成标记时会复用已有阶段。改过语料或特征配置时应换用新的工作目录。编译完整词图需要数分钟，取决于机器性能。Kaldi 的并行训练和浮点运算可能带来细小差异。

```sh
bash experiments/asr/kaldi_benchmark.sh train
bash experiments/asr/kaldi_benchmark.sh graphs
bash experiments/asr/kaldi_benchmark.sh decode
bash experiments/asr/kaldi_benchmark.sh score
.venv/bin/python -m pytest -q experiments/asr
```

只复核新样本时可将第三条命令改为 `bash experiments/asr/kaldi_benchmark.sh decode check`，第四条改为 `.venv/bin/python -m experiments.asr.kaldi_compare check --extended`。完整表写入 `runs/kaldi/`。每个分区的诊断日志包含识别内容，保留在本机。仓库仅记录 ID、长度、错误统计与参数。

### 还有多少正确词留在候选里

`.venv/bin/python -m experiments.asr.kaldi_coverage` 只在英文开发集上做事后诊断。它会读取标准答案，逐图寻找编辑距离最小的路径，临时路径用完即删除。这些数值不能作为识别成绩。501 个参考词中，小图最少错 56 词，官方三元表直接搜索最少错 42 词，换较大表重排后的图最少错 52 词。这说明重排时的剪枝也会删掉有用候选。VoxForge 单图最少错 28 词，适配后最少错 27 词。每张图的这个下限只适用于从该图选一条完整路径的算法，不能用来预测融合系统能达到的准确率。
