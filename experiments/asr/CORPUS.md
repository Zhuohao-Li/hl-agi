# 扩大声学训练集之后，哪些规则值得保留

这一轮只做英文和普通话，沿用 [Kaldi 的 GMM-HMM](KALDI.md)。声学模型从带转写的语音估计参数。语言模型用词串或字串计数。手写规则决定如何扩词、使用说话人变换、重排候选和合并结果。没有神经网络。代码、声学参数、解码图和语言表分别计量。

## 从录音到候选格

| 语言 | 工作区 | 声学训练清单 | 人数 | 时长 | 因词典缺项跳过 |
| --- | --- | ---: | ---: | ---: | ---: |
| 英文 | wide 和 deep 共用 | 28,413 | 250 | 100.17 h | 0 |
| 普通话 | wide | 35,630 | 239 | 44.20 h | 110 |
| 普通话 | corpus 和 context 共用 | 119,400 | 339 | 149.78 h | 338 |

- [LibriSpeech train-clean-100](https://www.openslr.org/12/) 去掉开发说话人 460 的 126 条录音。[AISHELL-1 train](https://www.openslr.org/33/) 去掉开发说话人 S0723。表中计数为词典过滤后用于强制对齐的录音数。普通话 `wide` 和 13 小时辅路的训练录音都包含在 `corpus` 内，各模型训练时长不能相加。数据版本、署名和摘要见 [英文加载器](libri_rest.py) 和[普通话加载器](aishell_rest.py)。
- 先从约 13 小时的 `scale` 模型做强制对齐。`wide` 和 `corpus` 复用三音素树和线性投影，重新估计高斯分布及说话人变换。英文 `deep` 这个目录存放从同一份 100 小时录音重建的决策树、LDA、MLLT 和说话人自适应 GMM。新树使用独立的解码图。
- 英文主路使用[扩一万词的图](SCALING.md#跨说话人复核)，扣除原语言模型，再加上 [OpenSLR 11](https://www.openslr.org/11/) 的四元概率。单路逆声学尺度为 15。融合版本分别用 18、9、9，按 2∶1∶1 合并主路与 [VoxForge GMM](kaldi_vox.py) 的原始和适配词格，最后做最小贝叶斯风险解码。VoxForge 是外部传统声学模型，未计入自有训练时长。
- 普通话的 MFCC 加入基频。某句未能估计出非单位说话人变换时，选第一遍候选，其余选最终候选。每个模型分别执行这条规则，用[同一张四元字串表](FOURGRAM.md)重算语言代价。双路版本再按 2∶1 融合主模型和独立重建树的 13 小时模型。
- 逐句核对不同分片的录音 ID。对融合输入额外检查 Kaldi 实际处理的格子数，发现任何缺失或归一化失败就停止。

## 在开发数据上对照

`dev` 和 `validation` 用于设计规则。`confirm` 每种语言各 40 人，每人 3 句，用来复核和选择系统。后两列的比较每次只改变一项，录音相同。WER 按词、CER 按字，把插入、删除和替换的总数除以参考单位总数。

| confirm | 改动 | 之前 | 之后 |
| --- | --- | ---: | ---: |
| [英文 100 小时](kaldi-wide-en-confirm.csv) | 融合主路三元换四元 | 436 / 2,564 · 17.00% | 340 / 2,564 · 13.26% |
| 英文 100 小时 | 固定四元、尺度 18，加入两路 VoxForge | 381 · 14.86% | 340 · 13.26% |
| [普通话 44 小时](kaldi-wide-zh-confirm.csv) | 固定按变换选路，三元换四元 | 362 / 1,735 · 20.86% | 302 / 1,735 · 17.41% |
| 普通话 44 小时 | 额外融入 13 小时模型 | 302 · 17.41% | 267 · 15.39% |

英文首行有 34 人改善、4 人持平、2 人退步。普通话末行有 20 人改善、17 人持平、3 人退步。按说话人配对重抽样一万次，两个降幅的 95% 百分位区间分别为 2.80 至 4.65、0.94 至 3.22 个百分点。这些区间未校正方案选择。

英文单路尺度 15 在 dev、validation 分别错 49/501 和 71/697，confirm 错 366/2,564。融合在较小的前两组分别错 59 和 79，换到更多说话人时逆转。只看最小开发集的 9.78% 会高估泛化能力。把估计变换的有效帧门槛从 500 降到 400，单路在 confirm 少错 8 词，融合总数持平，因此保留 500。

### 重建树和扩大语料各有多大贡献

| 方案 | dev | validation | confirm |
| --- | ---: | ---: | ---: |
| 英文 100 小时，旧树，单路尺度 15 | 49/501 | 71/697 | 366/2,564 · 14.27% |
| [英文 100 小时，新树及投影，单路尺度 15](kaldi-deep-en-confirm.csv) | 43/501 | 73/697 | 280/2,564 · 10.92% |
| 英文新树及投影，融合 VoxForge | 53/501 | 76/697 | 300/2,564 · 11.70% |
| [普通话 149.78 小时，旧树，单路](kaldi-corpus-zh-confirm.csv) | 67/188 | 52/553 | 274/1,735 · 15.79% |
| 普通话 149.78 小时，旧树加 13 小时辅路 | 70/188 | 52/553 | 248/1,735 · 14.29% |
| [普通话 149.78 小时，新树，单路](kaldi-context-zh-confirm.csv) | 68/188 | 46/553 | 235/1,735 · 13.54% |
| 普通话 149.78 小时，新树加 13 小时辅路 | 66/188 | 48/553 | 228/1,735 · 13.14% |

英文重建后的模型有 2,784 个声学状态和 50,000 个高斯分量。最后一次对齐覆盖全部 28,413 句。初始化时 SPN 噪声状态没有观测统计，需谨慎看待噪声及非语音事件的识别效果。相同尺度 15 下，新树与投影让 27 位确认集说话人改善、8 位持平、5 位退步。固定新树和尺度 18，三元换四元从 375 降至 280 词错。加入 VoxForge 多错 20 词。改成尺度 18、插词代价 −0.5，开发和验证合计从 116 错降到 112 错，确认集仍为 280 错。

普通话 `corpus` 初次适配后的对齐少 1 句，第 4 和第 9 次更新前重做对齐均覆盖全部 119,400 句。与 44 小时的双路版本比较，扩大语料后少错 19 字。按说话人重抽样的降幅区间为 −0.41 至 2.71 个百分点，样本还不足以排除没有改善的可能。

普通话 `context` 沿用相同的线性投影和初始适配变换，重建三音素决策树和高斯分布。最后一次对齐有两句失败，合计 8.095 秒，实际参与最后几轮估计的有 119,398 句、149.776 小时。评测不丢弃识别失败的录音。新树有 3,392 个声学状态、65,166 个高斯分量。融合时 9 位说话人改善、23 位持平、8 位退步，CER 降幅区间为 −0.41 至 1.42 个百分点。出于准确率优先的考虑，完整评测使用双路，并保留省 337 MiB 的单路命令。

### 候选里有没有正确答案

[词格诊断](kaldi_oracle.py)仅允许在英文 confirm 上利用已知转写计算单条路径的最低编辑距离。它与实际识别分开运行，结果不会传给解码器。100 小时 `wide` 主路的 120 句里，58 句能沿着格中的某条路径完全读对。即便每句都能选到与参考最接近的路径，仍有 161/2,564 个词错，合计 6.28%。这批参考有 47 个词次在词表之外。换成四元打分后，每句的最低错误数不变，实际 WER 降低来自候选排序变化。

重建英文树后，该下界降至 139/2,564，63 句含完整正确路径。词表和图外词数保持不变。下界的计算使用正确答案，不能当成可部署系统的识别成绩。

另外两条规则在 `wide` 确认集上没有超过固定融合。主路每词平均贝叶斯风险低于 0.05 时改走单路尺度 15，错 344 词。有非单位 fMLLR 变换时改走该单路，错 349 词。两者都没有用于最终听写。

## 复跑

在仓库根目录完成 [13 小时对照](SCALING.md) 和[四元模型及独立三音素树](FOURGRAM.md)。保留扩词图、原数据和特征目录。以下使用相同的分片数，硬件和 Kaldi 版本可能影响特征、对齐和浮点运算。预留充足磁盘供解压录音、训练归档和候选格使用。以下为首次运行顺序。英文扩词图只建一次，重放同一模型和词表时请跳过 `graph expand --system deep`，已有目录不会被覆盖。

```sh
set -e
uv run --with pyarrow==19.0.1 --with soundfile==0.13.1 python -m experiments.asr.libri_rest
uv run --with pyarrow==21.0.0 python -m experiments.asr.aishell_rest --shards 35
.venv/bin/python -m experiments.asr.kaldi_wide en all --nj 9
.venv/bin/python -m experiments.asr.kaldi_wide zh all --nj 8 --shards 8
.venv/bin/python -m experiments.asr.kaldi_wide zh all --nj 9 --shards 35
.venv/bin/python -m experiments.asr.kaldi_full --root .cache/kaldi/variants/en/expand --fourgram
.venv/bin/python -m experiments.asr.kaldi_tree en train --source wide --name deep --nj 9
.venv/bin/python -m experiments.asr.kaldi_variants graph expand --system deep
.venv/bin/python -m experiments.asr.kaldi_tree zh all --source corpus --name context --sat-only --nj 9 --graphs direct
mkdir -p runs/scale
for s in dev validation confirm; do
  for m in wide deep; do
    .venv/bin/python -m experiments.asr.kaldi_variants evaluate expand --system "$m" --split "$s" --nj 4 --both
    .venv/bin/python -m experiments.asr.kaldi_ablation en "$m" "$s" --expanded > "runs/scale/$m-en-$s.csv"
  done
  for m in wide corpus context; do
    .venv/bin/python -m experiments.asr.kaldi_scale_decode zh "$m" "$s" --graphs direct --nj 5
    .venv/bin/python -m experiments.asr.kaldi_ablation zh "$m" "$s" > "runs/scale/$m-zh-$s.csv"
  done
done
.venv/bin/python -m experiments.asr.kaldi_impact en full18_mix fourgram18_mix runs/scale/wide-en-confirm.csv
.venv/bin/python -m experiments.asr.kaldi_impact zh fourgram blend runs/scale/wide-zh-confirm.csv
.venv/bin/python -m experiments.asr.kaldi_impact zh fourgram blend runs/scale/context-zh-confirm.csv
.venv/bin/python -m experiments.asr.kaldi_oracle --system wide
.venv/bin/python -m experiments.asr.kaldi_oracle --system deep
```

## 只用已经听过的语音适配

同一批 confirm 按说话人分组，每人三句，按原始录音 ID 排序。每句只看当前和前面最多两句的音频。首句必须与逐条独立识别的结果完全一致。两侧都用同一模型的单路最终格和四元语言表，尺度固定 18。普通话没有第一遍回退，英文没有 VoxForge 辅助，分数与上面的融合实验分开解释。

| 语言 | 第一条错误数 | 第二条 | 第三条 | 独立识别 → 带历史 |
| --- | ---: | ---: | ---: | ---: |
| 英文 wide | 129 → 129 | 93 → 79 | 160 → 148 | 382 → 356 / 2,564 · 14.90% → 13.88% |
| 普通话 wide | 84 → 84 | 84 → 59 | 144 → 121 | 312 → 264 / 1,735 · 17.98% → 15.22% |
| 英文 deep | 81 → 81 | 69 → 71 | 130 → 112 | 280 → 264 / 2,564 · 10.92% → 10.30% |
| 普通话 context | 70 → 70 | 66 → 49 | 121 → 108 | 257 → 227 / 1,735 · 14.81% → 13.08% |

英文新模型的第二句合计多错两个词，改善主要来自第三句。独立条件和英文最终方案的错误总数碰巧都是 280，两者逆声学尺度分别为 18 和 15，不能假设逐词结果一致。

```sh
.venv/bin/python -m experiments.asr.kaldi_causal_eval confirm --system wide --fourgram
.venv/bin/python -m experiments.asr.kaldi_causal_eval confirm --lang en --system deep --fourgram
.venv/bin/python -m experiments.asr.kaldi_causal_eval confirm --lang zh --system context --fourgram
.venv/bin/python -m experiments.asr.kaldi_causal zh current.wav --history older.wav recent.wav --system wide --fourgram
```

这是按句更新的无监督说话人适配。传入同一人的录音后，程序会重新计算倒谱均值和两轮 fMLLR 变换。它不自动保留历史、不看用户转写，也不提供句内流式字幕。

## 本地听写

准备好上述模型后，可把听写和会话命令打成同一个 Python 文件。输入应为 16 kHz 单声道 PCM16 WAV。以下两条示例音频来自旧的 holdout 分区。可以直接换成自己的录音。

```sh
.venv/bin/python -B -S -m experiments.asr.kaldi_pack runs/scale/asr.pyz
.venv/bin/python -I runs/scale/asr.pyz en .cache/asr/holdout/en-0006.wav --system wide --lm fourgram
.venv/bin/python -I runs/scale/asr.pyz zh .cache/asr/holdout/zh-0017.wav --system wide --lm blend
.venv/bin/python -I runs/scale/asr.pyz causal en current.wav --system wide --fourgram --history previous.wav
.venv/bin/python -m experiments.asr.kaldi_budget .cache/kaldi/variants/en/wide/expand fourgram
.venv/bin/python -m experiments.asr.kaldi_budget .cache/kaldi/wide/zh charlm --companion .cache/kaldi/tree/zh
```

外部目录运行时加 `--base /完整路径/.cache/kaldi`，旁边保留 `.cache/asr`。压缩包只收录 Python 源码。还需要 Python 3.12、NumPy、Kaldi 和 OpenFst、脚本与已构建的模型。当前机器的 Kaldi 环境约 286 MiB，公共脚本约 5 MiB。上面两个 `wide` 配置的主要推理文件分别为 1,747.93 MiB 和 849.04 MiB。英文四元表约占 1.35 GB。训练数据、调试和解码缓存不属于部署包。
