# 短句适配与同人批量听写

这个版本在[上一代小包](SMALL.md)的 GMM-HMM 上改动了说话人变换、英文短语选择和两种语言的候选打分。语言仍需手动指定。运行时只读本地模型，不调用神经网络或外部转写服务。

## 两种不同的使用条件

默认每条 WAV 单独处理。最短的句子只有几十帧有效语音，无法可靠地估计一个 40 × 41 的自由变换。原先的做法往往直接跳过适配。新方案从训练集的说话人变换中减去单位阵，取前 80 个[奇异向量](small_adapt.py)。每个方向以绝对值最大的元素归一化，量化到有符号 8 位，解包时恢复单位范数。每个声学模型只需 131,200 字节。识别时根据第一遍候选估计系数，门槛是 60 个有效帧，每 5 帧最多放开一个方向。更新后再估计一次，仍然是单位阵时沿用首轮候选。各句之间不传递声学统计，也不需要用户提供纠正。

如果一批录音来自同一人，可以显式使用 `--same-speaker`。两条及以上录音共享倒谱均值和两轮完整的 fMLLR 变换。程序可以看到这位说话人整批音频，包括排在后面的录音。它不读参考文本，也不会跨调用保存声音。这是离线批处理，和[只使用前面录音的实验](OFFICIAL.md)应分开解读。普通话独立听写保留双路融合，同人批量听写只用 149.78 小时主模型。

### 英文和普通话的取舍

- 英文四元语言模型的原始词组不能全部放进小包。[剪枝规则](small_en.py)兼顾退回短后缀的代价和上下文的使用频率。后者结合已有概率、不同后继词的数量和退避权重做估计。二、三、四元表分别分配约 34%、40%、26% 的记录，块排序压缩后保留约 2,845 万条多词记录。量化和剪枝有损。
- 两种语言都按逆声学尺度 15、温度 1.5 计算后验，再用最小贝叶斯风险解码。英文每个词的代价减 0.25，补偿少输出的短词。普通话没有额外插字奖励。重排阶段只用候选格和模型分数。
- 所有选择使用开发录音。保留的两种条件各自只有一套固定参数，不按测试集错误率选用说话人、录音或候选分支。

## 开发数据上的取舍

下面每组 120 条录音来自 40 位开发说话人，每人三句。两种语言分别以 2,564 词、1,735 字为分母。这些录音参与选型，不能用来判断是否超过传统基线。英文这一轮沿用原来的词典。

| 确认集 | 上代逐句 | 本版逐句 | 本版同人三句 |
| --- | ---: | ---: | ---: |
| [英文 WER](adapted-confirm-en.csv) | 313 · 12.21% | 273 · 10.65% | 250 · 9.75% |
| [普通话 CER](adapted-confirm-zh.csv) | 227 · 13.08% | 195 · 11.24% | 198 · 11.41% |

英文逐句在原语言表、原尺度上仅切换到量化的低维变换，错误数从 313 降至 286。再换新语言表降至 281，最后调整温度和每词代价降至 273。单纯提高同一说话人在其他句中说过的词的权重，效果随语言表变化，未启用。

普通话逐句用低维变换后，原尺度下主路错 210 字、双路错 199 字。改用尺度 15 后分别为 201 和 195。在另两组开发录音上，主路的错误数合计从 110 增至 117，说明尺度变化的收益不稳定。同音字替换在双路上没有稳定的额外增益，未启用。

## 英文扩词

普通英语识别中，缺少一个人名常会产生几个相似的短词。按 [OpenSLR 11](https://www.openslr.org/11/) 的训练语料一元概率，从同一来源的公开发音词典中补入 100,000 个原词表没有的词。选择时不看开发集或测试集的生词清单。新增词只保留一种发音，并用一元代价退避。原有 16 位短语编号不变，解包时[生成发音路径和新词弧](small_lex.py)，在两套语法里同时追加 32 位编号。新增参数占 734,784 字节。

在[英文确认集](expanded-confirm-en.csv)上，词表外词次从 47 降到 14。独立听写的词错从 273 减至 253，WER 为 9.87%，14 句改善，4 句退步，102 句持平。同人三句的词错从 250 减至 234，WER 为 9.13%。这里把进入词表和实际识别正确分开统计。

| 扩词版交付文件 | 字节 |
| --- | ---: |
| Python 源码 | 197,697 |
| Kaldi 配置、脚本和许可 | 142,210 |
| 声学模型和说话人基底 | 30,306,668 |
| 英文词典和解码图材料 | 7,336,692 |
| 英文短语表 | 46,368,668 |
| 普通话词典和解码图材料 | 1,404,320 |
| 普通话字串表 | 12,894,177 |
| ZIP 目录与文件头 | 9,858 |
| **合计** | **98,660,290** |

此次构建的 SHA-256 为 `a6b67e639b894482f56bbb823b79884613db9a3d2fbc048e97c0c800724d0acb`。用下列命令生成扩词版，省略 `--lexicon` 可以重跑原词表对照。

## 构建和听写

在仓库根目录按[原版步骤](CORPUS.md#复跑)准备模型和训练资源，保留三个 SAT 训练目录里的 `trans.N` 变换。部署需要 Python、NumPy、Kaldi 和 OpenFst 及脚本工具。Kaldi 需要提供 `gmm-est-basis-fmllr` 和 `gmm-est-basis-fmllr-gpost`。打包器按实际文件大小检查严格小于 100,000,000 字节，包含源码、脚本、配置、所有双语模型和 ZIP 目录。通用运行环境、内存和展开缓存单列。

```sh
set -e
P=runs/adapted/hl-asr.pyz
W=runs/adapted/cache
mkdir -p runs/adapted
L=runs/adapted/librispeech-lexicon.txt
curl -fL https://www.openslr.org/resources/11/librispeech-lexicon.txt -o "$L"
.venv/bin/python -m experiments.asr.small_bundle "$P" --lexicon "$L"
.venv/bin/python -I "$P" info
.venv/bin/python -I "$P" prepare "$W"
.venv/bin/python -I "$P" listen en .cache/asr/holdout/en-0006.wav --work "$W"
.venv/bin/python -I "$P" listen zh .cache/asr/holdout/zh-0017.wav --work "$W"
```

同一人的多段录音按输入顺序输出，一段一行。将文件名换成本地单声道 16 kHz PCM16 WAV。混有不同说话人的文件应去掉批量适配参数。

```sh
.venv/bin/python -I "$P" listen en part1.wav part2.wav --same-speaker --work "$W"
```

## 复测方法

按[官方评测](OFFICIAL.md)准备固定录音和特征。下面的命令重新搜索，不依赖历史候选。完整测试使用 8 个分片。确认集的独立录音英文用 4 个分片、普通话用 6 个，同人批量均用 4 个。

```sh
set -e
for split in confirm official; do
  for lang in en zh; do
    base="runs/adapted/$split-$lang"
    jobs=8
    grouped=8
    if [ "$split" = confirm ]; then
      grouped=4
      jobs=4
      if [ "$lang" = zh ]; then jobs=6; fi
    fi
    set --
    if [ "$lang" = zh ]; then set -- --blend; fi
    .venv/bin/python -m experiments.asr.small_eval "$lang" "$@" --base "$W/kaldi" \
      --split "$split" --nj "$jobs" --output "$base-isolated.csv"
    .venv/bin/python -m experiments.asr.small_eval "$lang" --sessions --base "$W/kaldi" \
      --split "$split" --nj "$grouped" --output "$base-offline.csv"
    .venv/bin/python -m experiments.asr.small_paired "$lang" "$split" \
      "$base-isolated.csv" "$base-offline.csv" > "$base.csv"
  done
done
```

[评测程序](small_eval.py)只在批量模式读取录音编号以恢复说话人分组。英文按读者跨章节合并，普通话按说话人合并。声学搜索只拿到匿名编号、特征、分组和模型。批量模式允许整组音频参与适配，不能把这种成绩算作逐句独立或在线成绩。所有模式都是预测完成后才与参考文本计算编辑距离。

如果已有上一代小包的独立搜索工作区，可用 `--first-pass 旧工作区` 只复用第一次说话人无关搜索。校验分片数、模型、词表、图、特征、分组和每个候选格文件的 SHA-256 后，再估计两轮变换并重新搜索。用 `--stage decode` 和 `--stage score` 分段运行时要指定同一个 `--work`。计分前还会核对变换、最终候选格和参与搜索的说话人基底。[配对工具](small_paired.py)检查语种、协议、录音覆盖和参考长度，按说话人重抽样 10,000 次报告降幅区间。
