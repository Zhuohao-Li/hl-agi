# 普通话与英文的声学扩容实验

后续的[四元表对照](FOURGRAM.md)固定声学候选格，对比两种语言模型，并报告各自的文件大小。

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


## 同一套模型的后续试验

[逐项记录](kaldi-scale-trials.csv)包含中英文各两种开发分区和四种训练方式。`seed` 为原始模型，`speed` 加入 0.9 倍和 1.1 倍变速，`scale` 增加真实录音，`mmi` 在扩容模型上追加四轮提升式最大互信息估计。每行记录参考数和编辑次数。英文 `full_0.5_0` 表示主路权重 0.5、插词代价 0，普通话 `gate` 根据实际说话人变换选择解码结果。

| 普通话 validation 上的错字数，共 553 字 | 原始 | 变速 | 真实扩容 | 扩容加 bMMI |
| --- | ---: | ---: | ---: | ---: |
| 只用第一轮的对齐模型 | 114 | 111 | 103 | 103 |
| 只用适配后的最终模型 | 118 | 124 | 114 | 115 |
| 按实际变换选择 | 107 | 106 | 102 | 102 |

第一遍和第二遍的声学模型、搜索宽度均不同。短句缺少用于估计变换的有效语音帧时，Kaldi 可能给出单位变换。[选择规则](kaldi_gate.py)检查实际矩阵，单位变换使用第一遍候选，其他情况保留最终候选。它不需要发音时长阈值、说话人标签之外的信息或转写。共 36 句中，扩容模型有 31 句走第一遍。这里的数字属于开发实验，`--lm scaled` 仍对应第一轮已冻结的规则。

变速实验的准备和 bMMI 训练使用各自的目录。bMMI 脚本从已完成的 `scale` 目录执行，保留 SAT 的对齐和适配模型，只替换最终声学打分。

```sh
.venv/bin/python -m experiments.asr.kaldi_speed zh --nj 9
.venv/bin/python -m experiments.asr.kaldi_speed en --nj 9
(cd .cache/kaldi/scale/en && bash ../../../../experiments/asr/kaldi_mmi.sh 7)
(cd .cache/kaldi/scale/zh && bash ../../../../experiments/asr/kaldi_mmi.sh 4)
for lang in en zh; do
  .venv/bin/python -m experiments.asr.kaldi_scale_decode "$lang" mmi dev validation
done
for split in dev validation; do
  .venv/bin/python -m experiments.asr.kaldi_full --root .cache/kaldi/mmi/en --split "$split"
  .venv/bin/python -m experiments.asr.kaldi_trials en mmi "$split" --full
  .venv/bin/python -m experiments.asr.kaldi_trials zh mmi "$split"
done
```

## 让先前的录音帮助下一句

[短会话接口](kaldi_causal.py)按时间顺序接收同一说话人的最多两段已完成录音。每个请求重算前缀上的倒谱均值和两轮说话人变换，不读取转写，不自动保存说话人历史。每句需要完整的 WAV，不提供句内实时字幕。

```sh
.venv/bin/python -m experiments.asr.kaldi_causal zh current.wav --history older.wav recent.wav
.venv/bin/python -m experiments.asr.kaldi_causal_eval dev
```

[对照程序](kaldi_causal_eval.py)只用扩容后的 SAT 和 direct 图，保持解码参数一致。每种语言的内部开发集只有一位说话人，按原始录音编号排序，每三句清空历史，四组首句都必须逐词一致。普通话从 125/188 降至 110/188，英文从 118/501 降至 113/501。这里模拟的是按句到达的适配，不能与使用完整批次统计的开发分数直接比较。

## 跨说话人复核

从 AISHELL-1 的 dev 和 LibriSpeech 的 dev-clean 各取 40 人，每人按长度分层取 3 句。选取时排除旧验证录音。这个分区用于比较预选方案，后续还能据此选系统，因此与盲测分开报告。[逐句计数](kaldi-scale-confirm.csv)保留原始 ID 和编辑次数。以下结果使用同一套约 13 小时的声学参数，每句独立识别。

| 分区 | 初版扩容规则 | 只换一条规则 | 进一步改动 |
| --- | ---: | ---: | ---: |
| 英文 2,564 词 | 489 · 19.07% | 扩词后 481 · 18.76% | — |
| 普通话 1,735 字 | 369 · 21.27% | 按变换选择 352 · 20.29% | 新闻重排 350 · 20.17% |

英文按 OpenSLR 11 的一元概率和可用发音新增一万词，重建词 ID 对应的图和语言表。普通话的[新闻重排](kaldi_news.py)用双向字串计数重新比较候选，语料包括训练转写及 2011–2013 年 [WMT News Crawl](https://data.statmt.org/news-crawl/zh/)，参见[使用说明](https://statmt.org/wmt20/translation-task.html)和 [Barrault 等的论文](https://aclanthology.org/2020.wmt-1.1/)。新闻索引和额外词图合计约增加 102 MiB，本次比按变换选择少错 2 字。

同样的 80 人各组成一个三句会话，按录音 ID 排序，单独测量上节的历史适配。首句均与独立解码完全相同。每行保持同一模型和解码参数，只增加前面一至两句的录音。

| direct 单路 | 无历史 | 有历史 | 第二句错误数 | 第三句错误数 |
| --- | ---: | ---: | ---: | ---: |
| 英文 | 557 · 21.72% | 523 · 20.40% | 134 → 120 | 236 → 216 |
| 普通话 | 387 · 22.31% | 321 · 18.50% | 119 → 86 | 163 → 130 |

在前述扩容实验的基础上运行以下命令。首次需下载验证音频和新闻语料。扩词图只需构建一次。

```sh
uv run --with pyarrow==21.0.0 python -m experiments.asr.kaldi_confirm --audit
.venv/bin/python -m experiments.asr.kaldi_news
for lang in en zh; do
  .venv/bin/python -m experiments.asr.kaldi_scale_decode "$lang" seed confirm --shared-only
done
.venv/bin/python -m experiments.asr.kaldi_scale_decode zh scale confirm --graphs words
.venv/bin/python -m experiments.asr.kaldi_scale_decode en scale confirm
.venv/bin/python -m experiments.asr.kaldi_full --root .cache/kaldi/scale/en --split confirm
for action in graph decode rescore; do
  .venv/bin/python -m experiments.asr.kaldi_variants "$action" expand
done
.venv/bin/python -m experiments.asr.kaldi_variants evaluate expand --system scale --split confirm
.venv/bin/python -m experiments.asr.kaldi_shortlist > runs/scale-confirm.csv
.venv/bin/python -m experiments.asr.kaldi_causal_eval confirm
.venv/bin/python -m experiments.asr.kaldi_listen en .cache/asr/holdout/en-0006.wav --lm expanded
.venv/bin/python -m experiments.asr.kaldi_listen zh .cache/asr/holdout/zh-0017.wav --lm gated
```
