# 100 MB 内的中英文离线听写

本页记录[第一代小包的代码和结果](https://github.com/Zhuohao-Li/hl-agi/tree/10c1ae4/experiments/asr)。按本页命令复测请使用该版本。当前版本见[短句适配与同人批量听写](ADAPTED.md)。

[冻结的程序](https://github.com/Zhuohao-Li/hl-agi/commit/190dcf5)将两种语言的推理代码、配套脚本、配置和模型放在一个 **98,161,207 字节**的 Python 应用里。推理只用 CPU，采用传统 GMM-HMM、有限状态图和手写重排规则。训练集提供声学参数和语言统计。没有神经网络、录音库、联网推理或测试转写表。

## 完整测试结果

以[同一套原版测试](OFFICIAL.md)为对照。两种语言的错误率都略有上升，主要代价在英文。普通话每 10 万个参考字约多 8 次编辑，英文每 1,000 个参考词约多 7 次编辑。

| 语料 | 录音 / 说话人 | 原版 | 小包 | 变化及 95% 区间，百分点 |
| --- | ---: | ---: | ---: | ---: |
| [LibriSpeech test-clean · WER](small-official-en.csv) | 2,620 / 40 | 6,254 / 52,576 · 11.90% | 6,601 / 52,576 · **12.56%** | +0.66 [+0.41, +0.91] |
| [AISHELL-1 test · CER](small-official-zh.csv) | 7,176 / 20 | 17,090 / 104,765 · 16.31% | 17,098 / 104,765 · **16.32%** | +0.01 [−0.01, +0.03] |

英文 7 位说话人改善、1 位持平、32 位退步。普通话分别为 7、3、10 位。每次重抽样把同一个人的所有分区放在一起，再计算两套系统的错误率差。表中区间来自 [10,000 次配对重抽样](kaldi_impact.py)，按小包减原版报告，复测命令输出的降幅符号相反。普通话的区间包含零，不能证明压缩有稳定增益。两份语料是朗读录音，结果不代表噪声环境、自由对话或方言。

去掉历史抽样后，英文剩余 2,230 句，错误数从 5,254 增至 5,589，参考词数 44,501。普通话剩余 6,786 句，错误数从 16,144 增至 16,156，参考字数 99,050。这两个子集已计入上表。

## 体积如何计算

上限为十进制 100,000,000 字节。与本机去重后约 2.64 GB 的完整推理文件相比，交付体积缩小约 96.3%。[打包器](small_bundle.py)按应用的实际文件长度验收，超限或刚好等于上限都会拒绝交付。ZIP 使用 stored 模式，所有成员直接取出共 98,152,059 字节。声学和语言参数采用各自的紧凑二进制格式。推理时会生成更大的临时文件。

| 文件内容 | 字节 |
| --- | ---: |
| 共用 Python 源码和入口 | 179,948 |
| Kaldi 脚本、配置和许可文件 | 142,210 |
| 英文声学参数 | 10,754,395 |
| 普通话主路及辅助声学参数 | 13,869,757 + 5,288,916 |
| 英文词典和构图输入 | 6,601,908 |
| 普通话两路共用词典和构图输入 | 1,404,320 |
| 英文短语重排 | 47,016,428 |
| 普通话字串重排 | 12,894,177 |
| ZIP 文件头和目录 | 9,148 |
| **合计** | **98,161,207** |

运行环境另计。实测使用本机的 Python 3.12、NumPy、Kaldi 和 OpenFst 可执行文件及动态库，以及 shell、Perl、gzip 等系统工具。原有 Kaldi 环境约 286 MiB。预算不包含通用运行环境、构图时的临时空间、内存或可选的热启动缓存。构图工具与二进制格式按本仓库的 Kaldi 版本和小端平台验证。

### 冷启动和缓存

在本机从空目录运行打包后的应用，显式传入 Kaldi 工具路径，两种语言串行准备共耗时 1,022 秒。当时还在并行做全量评测。每 5 秒统计一次构建目录里的文件大小，按设备和 inode 去重，观测最大值 1,923,706,566 字节，保留的工作目录占 1,613,831,731 字节。短时峰值可能更高。上述两个数字都未计入应用本身、系统临时目录和运行库。实际冷启动和磁盘开销会因机器和并发数而变，100 MB 上限只适用于交付的代码和紧凑参数。

完整应用的 SHA-256 为 `97ea16c39db29948c539df14f3efd52726e153978f9cacba79418784a1b483a3`。这是本次构建结果，不同工具版本可能改变输出。

## 使用方法

打包前先按[完整版准备步骤](CORPUS.md#复跑)准备英文 deep 扩词图、普通话 context 和 tree 两个模型、训练文本及四元表。生成时需要本地训练资源，生成后只需分发 `hl-asr.pyz`，目标机器准备上述运行环境即可。模型和训练数据不提交到 Git。

```sh
set -e
P=runs/small/hl-asr.pyz
.venv/bin/python -m experiments.asr.small_bundle "$P"
.venv/bin/python -I "$P" info
```

一次性听写使用单声道 16 kHz PCM16 WAV。默认只构建指定语言的图，进程退出时释放临时目录。可以一次传入多条同语言录音，每条独立适配。首次构建需要数分钟。

```sh
.venv/bin/python -I "$P" listen en .cache/asr/holdout/en-0006.wav
.venv/bin/python -I "$P" listen zh .cache/asr/holdout/zh-0017.wav
```

多次使用可显式保留缓存。指定一个尚不存在的目录，确保准备和识别使用同一个程序文件。可用 `prepare --lang zh` 只建普通话。程序在仓库外运行时，准备阶段加 `--bin /absolute/path/to/kaldi/env/bin`。保留的缓存含绝对路径，应在目标机器上重新生成。

```sh
W=runs/small/work
.venv/bin/python -I "$P" prepare "$W"
.venv/bin/python -I "$P" listen en .cache/asr/holdout/en-0006.wav --work "$W"
.venv/bin/python -I "$P" listen zh .cache/asr/holdout/zh-0017.wav --work "$W"
```

上面两个示例使用已有缓存时分别输出 `this has indeed been a harassing day continued the young man his eyes fixed upon his friend` 和 `成交量环比大幅增加`，与完整版逐字一致。运行时间分别约 6 秒和 5 秒。两句只用于验证听写入口。

## 哪些表由规则替代

- **声学模型**。[定点编码](small_acoustic.py)保留状态拓扑、混合权重、决策树和特征变换。均值乘 1,024，对数精度乘 512 后取整。两套高斯按对应位置存差值，读入时重算高斯常数。这里存在量化误差。
- **解码图**。[英文](small_graph_en.py)根据首次访问标记和最长已知后缀推导目标状态。[普通话](small_graph_zh.py)从三字计数重建低阶计数、折扣和退避概率。两路普通话共享一份材料，再分别结合声学树和转移模型[构图](small_graph.py)。三张 HCLG 图的 SHA-256 均与原图一致。
- **普通话重排**。[后缀继承](small_zh.py)利用长上下文的后继字一定也出现在短后缀的后继集合中这一性质。只存相对排名和必要计数。12,750,244 条记录可逐条恢复，重建的语言表和投影与原版逐字节相同。
- **英文重排**。[剪枝](small_en.py)比较每个短语与实际可退回的短后缀，优先保留出现概率高、退回后损失大的短语。把部分丢弃的概率质量转给退避项。词按频率排序，记录排名间隔和量化分数。该步骤有损。
- **说话人适配**。[英文门控](kaldi_full.py)检查变换矩阵。若仍为单位阵，重排第一轮候选，否则重排适配后的候选。普通话继续使用原版双路 2∶1 融合。

## 开发阶段的取舍

确认集每种语言各 120 句，参与选型。以下结果只用于理解规则变化。完整测试另行计分。

| 同一批录音 | 错误数 / 参考数 | 错误率 |
| --- | ---: | ---: |
| [英文原版](kaldi-deep-en-confirm.csv) | 280 / 2,564 | 10.92% WER |
| [先按频率和搭配强度剪枝](small-confirm-en.csv) | 334 / 2,564 | 13.03% WER |
| 改按退回较短后缀的损失剪枝 | 320 / 2,564 | 12.48% WER |
| 再按是否成功适配选择候选 | 313 / 2,564 | 12.21% WER |
| [普通话原版](kaldi-context-zh-confirm.csv) | 228 / 1,735 | 13.14% CER |
| [普通话小包](small-confirm-zh.csv) | 227 / 1,735 | 13.08% CER |

英文三次试验固定量化声学模型和候选格。先在[第一版](https://github.com/Zhuohao-Li/hl-agi/commit/b64a5de)测频率剪枝，再用[后缀规则](https://github.com/Zhuohao-Li/hl-agi/commit/dbb26ce)和[适配检查](https://github.com/Zhuohao-Li/hl-agi/commit/190dcf5)逐项复测。对应英文 CSV 的 `frequency`、`suffix` 和 `final` 三列。`full` 是原版错误数，`recognized` 为小包最终输出长度。普通话只变化一个字，单凭确认集无法说明有稳定改善。

## 复测

使用[配对评测工具](small_eval.py)，复用[官方评测](OFFICIAL.md)的固定分片和声学特征。先用小包量化后的声学参数及原图重新搜索，再以成品包还原的模型和图核验全部搜索输入，匹配成功后才用小包的语言模型重排。英文和普通话全集各用 8 个分片，普通话 14,352 份候选全部进入双路合并。识别阶段看不到参考文本。按每条录音独立解码，复用同一轮候选时核对声学参数、图、特征、候选和变换的 SHA-256。计分时按原始标识配对，确认集逐句保存，官方全集按分区和自然说话人汇总。两种模式都检查参考总量。

```sh
set -e
for split in confirm official; do
  .venv/bin/python -m experiments.asr.small_eval en --base "$W/kaldi" \
    --split "$split" --output "runs/small/$split-en.csv"
  .venv/bin/python -m experiments.asr.small_eval zh --blend --base "$W/kaldi" \
    --split "$split" --output "runs/small/$split-zh.csv"
done
for lang in en zh; do
  .venv/bin/python -m experiments.asr.kaldi_impact "$lang" full final \
    "runs/small/official-$lang.csv" --grouped
done
```
