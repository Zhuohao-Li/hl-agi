# 普通话与英文的声学扩容实验

用 Kaldi 的 GMM-HMM 估计发音参数。手写规则只改变候选的排序、组合与选择。全程没有使用神经网络。目标是压低逐句识别的英文词错率 WER 和普通话字错率 CER，两个指标均按总编辑次数除以总参考长度计算。

## 第一轮，约 13 小时自建声学数据

[旧版](KALDI.md)和扩容版使用相同的词典、决策树、转移概率和解码图。对新增训练录音重新做强制对齐，保留真实的说话人分组。通过 SAT 更新均值、方差和混合权重，同时重估说话人变换。用独立目录保存新参数，原模型继续用于对照。

| 训练集 | 原录音 | 新录音实际采用 | 合计 | 说话人 | 小时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AISHELL-1 train | 3,309 | 7,508 | 10,817 | 199 | 13.30 |
| LibriSpeech train-clean-100 | 838 | 3,000 | 3,838 | 79 | 13.55 |

普通话新增的 7,531 句有 23 句缺少发音，按固定种子词典过滤。英文组合系统另用同一套 VoxForge GMM 和公开三元语言模型，训练小时数只统计本地拟合的部分。来源与许可见[原配方](KALDI.md)、[普通话增量](aishell_more.py)和[英文增量](libri_more.py)。

### 逐句对照

[固定规则](kaldi_scaled.py)在开发集与验证集上选择。每个官方验证或测试样本单独计算声学统计。不看相邻录音，不读参考文本，不在评分时学习。单人开发集沿用旧版的整组适配，对应[每种语言 12 句](kaldi-scale-dev.csv)，不并入逐句结果。

| 分区 | 每种语言 | 参考长度 | 旧版 | 只换规则 | 只扩声学 | 两项都换 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [普通话 validation](kaldi-scale-validation.csv) | 36 句 | 553 字 | 140 | 118 | 125 | **114 · 20.61%** |
| [英文 validation](kaldi-scale-validation.csv) | 36 句 | 697 词 | 153 | 143 | 131 | **106 · 15.21%** |
| [普通话 check](kaldi-scale-check.csv) | 40 句 | 590 字 | 171 | 167 | 147 | **138 · 23.39%** |
| [英文 check](kaldi-scale-check.csv) | 40 句 | 867 词 | 198 | 189 | 176 | **153 · 17.65%** |
| 普通话 holdout + fresh | 200 句 | 2,908 字 | 927 · 31.88% | 889 | **812 · 27.92%** | 816 · 28.06% |
| 英文 holdout + fresh | 200 句 | 4,086 词 | 937 · 22.93% | 902 | 855 · 20.93% | **740 · 18.11%** |

在[第一批](kaldi-scale-holdout.csv)和[第二批](kaldi-scale-fresh.csv)中，按自然说话人汇总扩容和重排的联合效果，英文 37 人改善、3 人退化，普通话 17 人改善、1 人持平、2 人退化。普通话的新规则在第一批少错 5 字，在第二批多错 9 字，合计比仅扩容多错 4 字。两批测试沿用最初冻结的规则，不按测试结果替换某一批的参数。

表中整数为编辑次数。`check` 已在上一轮使用过，[回归测试](test_kaldi_paired_scores.py)要求旧方案在每条录音上的错误数与上一版完全一致。另有各 80 句的 [blind](kaldi_blind.py) 保留作最终复核。新旧测试录音的 ID 和 PCM 摘要不同，但共享原测试集中的说话人。两批训练与官方评测的录音及说话人均无交集。所有样本量都小于完整官方测试集。

### 候选重排

* 普通话只保留稠密字三元图，在整张候选格上缩放声学代价并做最小贝叶斯风险解码。语言模型权重 18，后验温度 1.5。旧版需要三张图。
* 英文用 ConstArpa 在已有候选格上替换语言模型代价，避免重排时再次剪枝。`full` 仍使用 OpenSLR 11 已裁剪到 1e-7 的三元表。主模型权重 1/2，VoxForge 初次与适配后各 1/4。各路单独归一化后再合并。主路语言模型权重 18，辅助路 9。
* [开发试验](kaldi_trials.py)限制搜索分区。声调、同音纠错、变速扩增和多路融合分别对照。单次收益不稳定的规则没有加入这版听写。

### 使用与复核

在[原配方](KALDI.md)已完成训练、建图和解码的基础上，在仓库根目录运行。训练前先按相应模块文档安装数据准备依赖。两个增量语料均有固定清单摘要，实际使用的训练行另存 `train.sha256`。

```sh
uv run --with pyarrow==19.0.1 --with soundfile==0.13.1 python -m experiments.asr.libri_more
uv run --with pyarrow==19.0.1 python -m experiments.asr.aishell_more
.venv/bin/python -m experiments.asr.kaldi_validation
.venv/bin/python -m experiments.asr.kaldi_blind
.venv/bin/python -m experiments.asr.kaldi_full
for lang in en zh; do
  .venv/bin/python -m experiments.asr.kaldi_scale_decode "$lang" seed validation
  .venv/bin/python -m experiments.asr.kaldi_expand "$lang" all --nj 9
  .venv/bin/python -m experiments.asr.kaldi_scale_decode "$lang" scale dev validation check holdout fresh
done
mkdir -p runs
for split in dev validation check holdout fresh; do
  for root in .cache/kaldi/en .cache/kaldi/scale/en; do
    .venv/bin/python -m experiments.asr.kaldi_full --root "$root" --split "$split"
  done
  .venv/bin/python -m experiments.asr.kaldi_paired "$split" > "runs/paired-$split.csv"
done
.venv/bin/python -m experiments.asr.kaldi_audit
.venv/bin/python -m experiments.asr.kaldi_size --scaled
.venv/bin/python -m experiments.asr.kaldi_listen en .cache/asr/holdout/en-0006.wav --lm scaled
.venv/bin/python -m experiments.asr.kaldi_listen zh .cache/asr/holdout/zh-0017.wav --lm scaled
```

上述 WAV 演示只需本机模型和单条 16 kHz、单声道 PCM16 音频。两种语言共用的选择规则文件为 517 字节。推理还依赖解码代码、Python 和 Kaldi。按[相同口径](kaldi_size.py)统计的主要文件从 885.32 MiB 减至 747.19 MiB，普通话 319,218,403 字节，英文 464,263,778 字节。仅统计模型、图和重排所需文件，排除程序、运行时、训练数据、特征和实验缓存。
