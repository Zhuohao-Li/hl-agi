# 逐句独立听写，覆盖两份完整测试集

训练和筛选过程见[声学数据扩容与候选重排](CORPUS.md)。[锁定的评测代码](https://github.com/Zhuohao-Li/hl-agi/commit/f057a7c)记录了最终主模型、组合方法和计分方式。两种语言均使用传统 GMM-HMM 和统计语言模型，推理时不调用神经网络或远程服务。

## 完整结果

| 语料和指标 | 录音 / 人数 | 全集错误数 / 参考总量 | 去掉过往抽样后 |
| --- | ---: | ---: | ---: |
| [LibriSpeech test-clean · WER](kaldi-official-en.csv) | 2,620 / 40 | 6,254 / 52,576 · **11.90%** | 5,254 / 44,501 · 11.81% |
| [AISHELL-1 test · CER](kaldi-official-zh.csv) | 7,176 / 20 | 17,090 / 104,765 · **16.31%** | 16,144 / 99,050 · 16.30% |

英文没有达到个位数 WER。选型时，英文在较小的开发和验证集上合计为 116/1,198，即 9.68%，扩大到 40 位说话人的确认集后是 10.92%。普通话确认集为 13.14%。两者在完整测试集上的错误率都更高。这里测量的是两个朗读语料库，不能据此推断自由对话、远场噪声或方言的识别效果。

## 同一批盲测录音上的前后对照

以下为每种语言预留的 80 句，仅在两套系统都完成识别后计分。错误率的降幅使用未舍入的编辑次数计算。

| 每种语言 80 句 | 原组合 | 最终方案 | 降幅及 95% 区间，百分点 |
| --- | ---: | ---: | ---: |
| [英文，1,761 词](kaldi-blind-en.csv) | 372 · 21.12% | 185 · **10.51%** | 10.62 [8.13, 13.03] |
| [普通话，1,220 字](kaldi-blind-zh.csv) | 336 · 27.54% | 187 · **15.33%** | 12.21 [8.72, 16.20] |

英文 31 人改善、6 人持平、3 人退步，普通话 20 人均改善。按自然说话人配对重抽样 10,000 次，同一个人所有句子同时进入或退出该次样本，取降幅的第 2.5 和 97.5 百分位。[统计程序](kaldi_impact.py)固定了随机种子。区间仅反映这组样本的波动，不能用来比较不同论文或不同语料上的数字。

## 评测边界

1. 准备 [LibriSpeech test-clean](https://www.openslr.org/12/) 和 [AISHELL-1 test](https://www.openslr.org/33/)。[源数据检查](kaldi_official.py)固定 Parquet 分片和录音摘要，核验音频、原始编号与规范化转写。[训练清单审计](kaldi_disjoint.py)逐条比对原始录音编号、解码后的 PCM 和自然说话人编号。两个主模型及普通话辅助模型的声学训练清单与各自测试集的三类重合均为零。该检查不涵盖外部语言模型或 VoxForge 的原始训练档案。
2. 完整测试集各含以前抽样过的 390 句，其中各 80 句预留作 `blind`。因此还分别报告去除全部历史样本的 `new` 分区，英文 2,230 句、普通话 6,786 句。盲测和新增分区都是全集的子集，不能与全集相加。旧抽样和新增录音也可能来自相同的测试说话人。
3. 预处理和固定辅助路可以预先运行。按完整句提取特征，为每句分配独立适配编号。各句的适配统计不跨录音共享。识别器不接收参考转写、测试分组或用户纠正。识别器选型使用 dev、validation 和 confirm，主路解码和正式计分前锁定。本次准备英文特征时还产生了 VoxForge 候选，最终系统没有使用。冻结版的 shared 阶段只准备特征。
4. [对照系统](kaldi_control.py)使用旧的 `kaldi_listen --lm ensemble`，只重放盲测的 80 句。两个系统的 SAT 读取同一份特征和均值归一化统计，避免分片顺序影响加噪预处理。英文只在旧基线使用 VoxForge，它从相同特征逐句重算均值。新系统在盲测上的预测直接按原始 ID 从全集中抽取。不能由此推算旧系统在完整测试集上的表现。
5. [规范化](speech.py)将英文转为小写，保留词内撇号，普通话按汉字和其他字母数字字符计数。[编辑距离](kaldi_score.py)保留词表外错误，汇总每句的替换、插入、删除次数再除以参考总量。空预测计为全部删除，缺少整句输出或融合分支不完整会中止评测。

## 本机听写

完成[模型准备](CORPUS.md#复跑)后，在仓库根目录执行。录音格式为 16 kHz 单声道 PCM16 WAV。把示例文件名换成自己的录音即可。

```sh
set -e
.venv/bin/python -B -S -m experiments.asr.kaldi_pack runs/scale/asr.pyz
.venv/bin/python -I runs/scale/asr.pyz en .cache/asr/holdout/en-0006.wav --system deep --lm single
.venv/bin/python -I runs/scale/asr.pyz zh .cache/asr/holdout/zh-0017.wav --system context --lm blend
.venv/bin/python -I runs/scale/asr.pyz zh .cache/asr/holdout/zh-0017.wav --system context --lm charlm
```

英文选择 100.17 小时重建树、扩词图、四元重排和单路最小风险解码，逆声学尺度 15。普通话选择 149.78 小时重建树，确认说话人变换生效后才切换到适配格，按 2∶1 融入 13 小时模型，使用四元字串重排。第三条听写命令只用普通话主路，适合磁盘受限时尝试。在线模式见[短会话对照](CORPUS.md#只用已经听过的语音适配)。

| 部署内容 | 大小 |
| --- | ---: |
| 两种语言共用的 Python 客户端源码，含启动脚本 | 131,311 B |
| 同一份源码压成的 `asr.pyz` | 40,150 B |
| 英文单路声学模型、图和语言表 | 1,745,633,105 B · 1,664.77 MiB |
| 普通话双路声学模型、图和语言表 | 920,312,125 B · 877.68 MiB |
| 普通话只用主路 | 567,194,381 B · 540.92 MiB |

压缩包不含模型。每种配置按[去重后的主要推理文件](kaldi_budget.py)统计，此外需要 Python、NumPy、Kaldi、OpenFst 和配套脚本。当前本机 Kaldi 环境约 286 MiB，脚本约 5 MiB。打包工具收录 24 个 Python 模块的完整源码，部分模块也包含训练和评分函数。模型文件按设备号和 inode 去重后汇总逻辑字节，不含特征配置、程序和脚本。

## 复现全集及盲测对照

先按[扩容说明](CORPUS.md#复跑)生成模型，保留六批抽样的缓存及 `kaldi_blind` 导出的 `.cache/kaldi/{en,zh}/data/blind`。评测用固定 8 个分片，完整解码无需重新生成声学模型。成功完成共享特征、主路、普通话辅路后才能启动计分。重做共享特征会使已有的完成标记失效。

```sh
set -e
.venv/bin/python -m experiments.asr.kaldi_official --download
uv run --with pyarrow==19.0.1 --with soundfile==0.13.1 python -m experiments.asr.kaldi_official --prepare --audit --export .cache/kaldi
.venv/bin/python -m experiments.asr.kaldi_disjoint en .cache/kaldi/deep/en
.venv/bin/python -m experiments.asr.kaldi_disjoint zh .cache/kaldi/context/zh
.venv/bin/python -m experiments.asr.kaldi_disjoint zh .cache/kaldi/tree/zh
for lang in en zh; do
  .venv/bin/python -m experiments.asr.kaldi_official_run "$lang" shared
  .venv/bin/python -m experiments.asr.kaldi_official_run "$lang" primary
  if [ "$lang" = zh ]; then
    .venv/bin/python -m experiments.asr.kaldi_official_run zh companion
  fi
  .venv/bin/python -m experiments.asr.kaldi_official_run "$lang" score
  .venv/bin/python -m experiments.asr.kaldi_impact "$lang" seed final "runs/official/blind-$lang.csv"
done
.venv/bin/python -m experiments.asr.kaldi_budget .cache/kaldi/variants/en/deep/expand fourgram --no-vox
.venv/bin/python -m experiments.asr.kaldi_budget .cache/kaldi/context/zh charlm --companion .cache/kaldi/tree/zh
.venv/bin/python -m experiments.asr.kaldi_budget .cache/kaldi/context/zh charlm
```

源录音及模型不提交到 Git。每种语言的全集 CSV 按自然说话人和样本分区存储计数。盲测 CSV 仅记录原始 ID、参考单位数和新旧系统错误数。与第三方报告比较时，须核对训练语料、转写规范化和是否允许同一说话人的多句共享统计。

## 短会话适配

完整测试时没有使用会话历史。英文全集计分后，另外固定了[会话抽样方案](https://github.com/Zhuohao-Li/hl-agi/commit/0e2c067)，沿用确认集的短会话规则。只从各自的 `new` 分区抽取，同一说话人的录音按原始 ID 字典序排列。每三句组成一组，忽略不满三句的尾部，在全部完整组中等距选择 8 组。分组模拟同一人的连续输入，并不表示语料记录了真实对话。

| 同一份单路模型 | 独立解码 | 有历史 | 改善 / 持平 / 退步的人数 |
| --- | ---: | ---: | ---: |
| [英文 960 句](kaldi-sessions-en.csv) | 2,386 / 20,545 · 11.61% | 2,244 / 20,545 · 10.92% | 26 / 5 / 9 |
| [普通话 480 句](kaldi-sessions-zh.csv) | 1,401 / 7,020 · 19.96% | 1,109 / 7,020 · 15.80% | 19 / 1 / 0 |

两个条件都只用主路最终格和四元重排，逆声学尺度为 18。每次只给到当前录音，历史条件再给同组已经出现的一两段音频，用来更新倒谱均值和两轮说话人变换。训练转写、未来录音和用户纠正都没有进入这一步。首句 480 对逐词或逐字一致。英文第二句少错 48 词，第三句少错 94 词。普通话分别少错 130 字、162 字。按说话人重抽样的降幅区间为英文 0.39 至 1.00、普通话 2.75 至 5.76 个百分点。这些样本属于已有测试集，解码设置也与主表不同，应当只比较同一行的两个条件。

第一次把不同会话放在同一个解码进程内，部分组的首句不一致，校验失败，未计分。Kaldi 在同一进程内复用解码器，哈希表扩容会保留，可能影响后续搜索次序。修正后每一组三句分别启动两套独立进程，保留原抽样和首句校验。正式全集使用固定分片，适配统计逐句独立，切换分片数仍可能改变搜索细节。

```sh
set -e
.venv/bin/python -m experiments.asr.kaldi_sessions en --nj 8 > runs/official/sessions-en.csv
.venv/bin/python -m experiments.asr.kaldi_sessions zh --nj 4 > runs/official/sessions-zh.csv
for lang in en zh; do
  .venv/bin/python -m experiments.asr.kaldi_impact "$lang" isolated history "runs/official/sessions-$lang.csv"
done
.venv/bin/python -I runs/scale/asr.pyz causal en current.wav --history older.wav recent.wav --system deep --fourgram
.venv/bin/python -I runs/scale/asr.pyz causal zh current.wav --history older.wav recent.wav --system context --fourgram
```

历史录音按时间先后传入。该接口在拿到一整句后识别，不保存用户录音，也不会自动学会从未出现过的新词或方言。
