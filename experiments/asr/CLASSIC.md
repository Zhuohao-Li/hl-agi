# 复用传统 ASR 的模型和规则

## 论文中的基线

| 论文系统 | 用了什么 | 报告值 |
| --- | --- | ---: |
| [AISHELL-1 表 5](https://arxiv.org/pdf/1709.05522#page=4) | 约 150 小时训练语音，GMM-HMM、MLLT、说话人自适应训练和三元语言模型 | 12.23% CER |
| [LibriSpeech 表 3](https://danielpovey.com/files/2015_icassp_librispeech.pdf#page=4) | 960 小时训练语音，说话人自适应 GMM，完整四元语言模型重排 | 8.04% test-clean WER |

普通话的 [2017 年原始结果](https://github.com/kaldi-asr/kaldi/blob/aedc2fe6f7a6310bb75de8d59bf0482529d67bab/egs/aishell/s5/RESULTS#L6)对应 `tri5a`。若从 Kaldi 重训，普通话参考[原始脚本](https://github.com/kaldi-asr/kaldi/blob/aedc2fe6f7a6310bb75de8d59bf0482529d67bab/egs/aishell/s5/run.sh#L115-L131)，做到 `tri5a` 的 fMLLR 解码为止。[现行 AISHELL 资源](https://www.openslr.org/33/)的辅助包名是 `resource_aishell.tgz`，老脚本中的名称已过时。英语参考 [LibriSpeech 配方](https://github.com/kaldi-asr/kaldi/blob/master/egs/librispeech/s5/run.sh)，做到 `tri6b` 的 `fglarge` 重排为止。两份脚本后续还有神经网络训练，运行时要明确截断，设置起始 stage 不能限定结束位置。

在[公开模型目录](https://kaldi-asr.org/models.html)和数据发布页没有找到与这两组数字配套的完整解码文件。这次没有运行原论文的大规模训练。仓库使用自己的高斯混合声学包，普通话约 4.06 小时、英文约 3 小时的训练语音，直接接入 [OpenSLR 11](https://www.openslr.org/11/) 发布的 `3-gram.pruned.3e-7.arpa.gz`，并单独测试特征适配和参数压缩。原论文英文最终重排使用的四元表更大。论文和本地抽样不能当成同条件复现。

## 分开测量三项变化

1. [语音包压缩](reduce_voice.py)从现有 32 分量开始，按合并引起的加权 KL 损失选择相近高斯。损失除以合并权重的平方根，降低丢掉少见发音的风险。每一步先保留一阶矩和对角二阶矩，最后重新量化成四位参数。原词典、词序、上下文偏移和声调映射可继续用。普通话 `.hlc` 从 217,530 B 缩到 125,193 B，英文从 252,409 B 缩到 188,015 B。
2. [单句特征适配](feature_adapt.py)用首遍转写做强制对齐，给静态倒谱和两组差分估计共享的 13×14 仿射变换。用向单位矩阵收缩的约束减轻短句过拟合。变换仅用于当前句的第二次识别，随后丢弃。无需用户提供答案，推理成本增加。声学模型训练时没有联合估计每个说话人的变换，不能据此声称做了完整 SAT。
3. [英文语言模型](arpa.py)只保留当前词典可输出的词，比较两个前词下的条件概率与单词概率。若公开的书面语料给出的关联更强，就用其增益的四分之三补充原有词对评分。原表读取 ARPA 的回退权重。压缩表按预期出现频次和增益裁剪，词 ID 用两字节，正增益用一字节。它只提供重排加分，无法恢复原始概率。两种方案都沿用相同的首遍候选格。

## 实测结果

同一批录音每种方法均从原始 WAV 开始计算，没有逐句反馈。每批普通话 100 句、英文 100 句，合计 2,908 个汉字和 4,086 个英文词。表内按累计错误数除以累计参考长度计算。数据与[听写实验](DICTATION.md)相同。这是追加对照，两个分区都已用于先前报告。权重在[开发集](classic-dev.csv)试验，看到小表和原表差距后又加测了中等表和两遍组合，未留第三批盲测。

| 版本 | [第一批](classic-holdout.csv) | [第二批](classic-fresh.csv) | 两批合计 |
| --- | ---: | ---: | ---: |
| 普通话 · 原 wide | 54.24% | 57.48% | 55.88% |
| 普通话 · 新版听写 | 46.11% | 50.95% | 48.56% |
| 普通话 · 新版 + 16 分量 | 49.10% | 51.43% | 50.28% |
| 普通话 · 新版 + 单句适配 | 46.31% | 50.68% | 48.52% |
| 英语 · 原 wide | 61.04% | 61.19% | 61.11% |
| 英语 · 新版听写 | 58.35% | 57.45% | 57.93% |
| 英语 · 新版 + 16 分量 | 58.86% | 60.78% | 59.77% |
| 英语 · 新版 + 小表（38,370 B） | 57.84% | 56.88% | 57.39% |
| 英语 · 新版 + 中等表（243,562 B） | 55.90% | 56.99% | 56.41% |
| 英语 · 新版 + 官方三元表（13,654,242 B） | 52.52% | 55.01% | 53.70% |
| 英语 · 新版 + 官方三元表 + 单句适配 | **50.53%** | **54.81%** | **52.55%** |

**取舍。** 普通话适配后两批合计只少错 1 字，第一批还多错 3 字。英文原表加单句适配共少错 220 词，代价是更大的语言模型和第二遍搜索。小表仅留下 8,192 个词对与 4,096 个三元组，节省约 99.72% 的三元表存储，但只少错 22 词。表中容量只算新增的英语上下文数据，需另计程序与原语音包。原始 ARPA 解压后按 Python 字典存储，实际内存消耗更大。两种语言的 16 分量包合计节省 156,731 字节，均有精度损失。

## 运行与复现

先按[听写步骤](DICTATION.md#自己试)准备 `wide` 包与基础词表。以下命令首次会从 OpenSLR 11 下载并校验三元语言模型。正式推理只读本地文件。语音压缩工具拒绝覆盖已有文件。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m experiments.asr.arpa
.venv/bin/python -m experiments.asr.arpa --pairs 65536 --triples 32768 --output .cache/asr/en.medium
for lang in zh en
do
  .venv/bin/python -m experiments.asr.reduce_voice ".cache/asr/$lang-wide.hlc" ".cache/asr/$lang-reduced.hlc" --components 16
done

.venv/bin/python -m experiments.asr.dictate zh .cache/asr/holdout/zh-0017.wav --voice .cache/asr/zh-reduced.hlc
.venv/bin/python -m experiments.asr.dictate en .cache/asr/holdout/en-0006.wav --arpa-source --adapt
.venv/bin/python -m experiments.asr.dictate en .cache/asr/holdout/en-0006.wav --arpa
.venv/bin/python -m experiments.asr.dictate en .cache/asr/holdout/en-0006.wav --arpa-table .cache/asr/en.medium
```

第一个英文例子里，「this has indeed been」四个词全部恢复，「a harassing day」依然错成「a her resting they」。相关程序可按需指定 `--notes` 在后续句子使用个人词汇纠正。

```sh
mkdir -p runs
for split in dev holdout fresh
do
  .venv/bin/python -m experiments.asr.score_classic --split "$split" --jobs 4 > "runs/classic-$split.csv"
  diff -u "experiments/asr/classic-$split.csv" "runs/classic-$split.csv"
done
```

逐句表还记录了便携版的一遍和两遍结果（`pocket`、`adapted`）、同时用小表和 16 分量的结果（`compact_reduced`），以及完整听写加单句适配（`second_pass`）。`official` 指自写系统使用公开三元表，`second_official` 再加单句适配。英文专用列在普通话行留空。
