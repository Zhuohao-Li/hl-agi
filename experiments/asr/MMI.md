# 固定解码图，更新声学模型

在[扩词版](ADAPTED.md)上检查英文错词时，我们想区分两个因素。词典不足会让有些单词根本进不了候选。即使正确单词已经在词典里，相近发音也会让声学模型选错。这个实验保持词典、语言表、特征、初次识别模型和候选重排不变，只更新说话人适配后的高斯混合模型。

## 英文完整测试

[LibriSpeech test-clean](mmi-official-en.csv) 共 2,620 条录音、52,576 个参考词。四轮模型的逐句 WER 是 **9.38%**（4,934 错），同一读者离线批量是 **9.20%**（4,839 错）。逐句距离低于 8% 还需减少 728 次编辑错误，批量还需减少 633 次。移除历史抽样的 390 条后，剩余 2,230 条录音的逐句和批量 WER 分别为 9.41% 和 9.20%。

对比扩词版，两种条件都少错 518 词。逐句条件下 38 位读者改善、1 人持平、1 人退步，按人重抽样的降幅区间为 0.78 到 1.20 个百分点。对比最初小包，逐句条件下 40 位读者全部改善。新版内，批量比逐句少错 95 词，降幅区间为 −0.06 到 0.43 个百分点。

## 训练方法

训练集有文字标注。先固定每条训练录音与正确读音的对齐，再用较宽松的一元语言模型搜索容易混淆的路径。Boosted MMI 提高发音错误的竞争路径在训练时的权重，通过扩展 Baum–Welch 算法调整高斯均值、方差和混合权重。更新的目标是拉开正确路径和这些竞争路径的分数差距。所有估计都用传统 GMM-HMM 完成。

部署时只留下更新过的参数。为复用原图，[导出代码](small_mmi.py)检查决策树、特征投影和状态转移，恢复文本转换前精确的转移代价。打包时再核对首轮模型和导出字节。训练候选格与训练语音都不进入交付包。

[训练审计](small_mmi_audit.py)逐分片检查训练键、成功和失败的搜索、每轮统计量的帧数和最终模型。搜索失败只允许发生在生成训练候选格时，后续每轮都要完整使用成功的部分。评测时任何漏句都会中止计分。

## 英文开发集

训练使用 LibriSpeech train-clean-100。28,413 条对齐录音中有 2 条搜索没有到达终态，编号为 `1235-021002` 和 `4088-013591`。每轮实际使用 28,411 条、36,009,291 帧。训练时搜索参数为 beam 8、lattice beam 4、最多 1,250 个活跃状态、boost 0.05。

| 模型 | 120 句逐句错词 / 2,564 | 120 句同人三句错词 / 2,564 | [另 36 句](mmi-validation-en.csv)逐句错词 / 697 |
| --- | ---: | ---: | ---: |
| [扩词版](expanded-confirm-en.csv) | 253 | 234 | 56 |
| [四轮更新](mmi4-confirm-en.csv) | 232 | 217 | 50 |
| [八轮更新](mmi8-confirm-en.csv) | 244 | 224 | 59 |
| [十二轮更新](mmi12-confirm-en.csv) | 277 | 264 | 64 |

两组都来自 dev-clean，参与选择模型。120 句来自 40 位读者。逐句条件下，四轮更新比扩词版少错 21 词，19 人改善，13 人持平，8 人退步。各配对 CSV 的 `previous` 列始终是[最初小包](SMALL.md)的逐句结果，比较相邻版本要按相同录音取同名列。

第四、八、十二轮的训练目标依次升至 0.26570、0.28568、0.30650。开发集的错误却在第四轮之后增加，三个条件下都是四轮最低。选择四轮，压缩后的英文声学参数为 10,949,820 字节，比扩词版增加 195,425 字节。

另一次对照把[普通话的第三次变换](ADAPTED.md#普通话短句的第三次变换)用于英文。120 句的逐句错误数从 232 降至 227，另 36 句却从 50 升至 51，保留两次变换。

### 搜索与重排分别留下了多少错误

在 120 句英文开发录音上，四轮模型实际错 232 词。识别完成后再用参考文字从每张候选格中选出编辑距离最小的一条路径，合计仍错 65 词。84 句的候选中已包含完整正确的路径，词表外共有 14 个词次。四元语言模型重排前后，同一句所能选到的最小编辑距离没有变化。这说明值得进一步研究如何从已有候选里选词。

这里的 65 错是借助答案检查候选覆盖，不能作为识别成绩。下列命令只接受英文逐句确认集，另建临时目录执行[诊断](kaldi_oracle.py)，不把答案写入模型或听写程序。

```sh
.venv/bin/python -m experiments.asr.small_eval en --base "$W/kaldi" --split confirm \
  --nj 4 --work "$D/inspect" --output "$D/inspect.csv"
.venv/bin/python -m experiments.asr.kaldi_oracle --compact "$W/kaldi" "$D/inspect"
```

### 为什么保留原来的短词代价

四轮模型上有一条看起来有用的规则。在同一份四元格上再做一次最小贝叶斯风险解码，只给一到两个字母的单词减 0.4 代价，温度改为 2，取消普遍的插词奖励。若两份输出词数相等且去掉不超过四个字母的词后序列相同，保留原结果，其他情况选第二份。这样在 120 句逐句开发录音上从 232 错降到 219 错，另 36 句从 50 降到 49。

固定这条规则后，从 dev-clean 排除上述两组和早期 `dev` 工作区用过的录音，按每位读者的原始录音 ID 计算 `SHA256("arbiter/" + id)`，各取散列值最小的六条。[另 240 句](short-words-en.csv)共 5,407 词。原方案错 503 词，新规则错 504 词。39 句输出有变化，14 句改善，13 句退步。按 40 人重抽样的降幅区间为 −0.28 到 0.20 个百分点。没有观察到稳定收益，交付包省去这次重排。

## 普通话开发集

从 149.78 小时主模型出发，保留原有音高特征和声调区分，辅助模型保持不变。119,400 条训练录音有 2 条在原始 SAT 对齐时失败，先按编号、帧长和文本清单核实并排除。其余 119,398 条中有 1 条 `S0080-035416` 在竞争路径搜索时失败。四轮各使用 119,397 条录音、53,681,786 帧。搜索参数为 beam 7、lattice beam 3、最多 950 个活跃状态、boost 0.05。压缩后主模型为 14,164,983 字节，增加 295,226 字节。

| 模型 | 120 句逐句错字 / 1,735 | 120 句同人三句错字 / 1,735 | [另 36 句](mmi-validation-zh.csv)逐句错字 / 553 |
| --- | ---: | ---: | ---: |
| [原声学模型](adapted-confirm-zh.csv) | 195 | 198 | 47 |
| [只加一次短句适配](refine-zh.csv) | 190 | 198 | 40 |
| [只更新声学模型](mmi4-confirm-zh.csv) | 174 | 181 | 38 |
| [更新模型并加一次短句适配](mmi4-refined-confirm-zh.csv) | 166 | 181 | 36 |

两组录音均来自 AISHELL-1 dev。两次改动叠加后，120 句逐句条件下比原声学模型少错 29 字，17 人改善、19 人持平、4 人退步。两次批量结果各复用一份，因为额外适配只影响逐句模式。普通话逐句使用主、辅两路 2∶1 融合，批量只用主路，批量还可以利用同一个人后续的录音。

## 双语包的大小和用法

以下文件同时包含中英文听写功能，按实际交付的 ZIP 应用逐项计数。Python 源码原样写入，声学参数、词典和语言模型按各自格式压缩。上限按十进制 100,000,000 字节计算。

| 内容 | 字节 |
| --- | ---: |
| 应用 Python 源码 | 199,415 |
| Kaldi 配置、脚本和许可 | 142,210 |
| 双语声学模型及说话人基底 | 30,797,319 |
| 英文词典及解码图材料 | 7,336,692 |
| 英文四元语言表 | 46,368,668 |
| 普通话词典及解码图材料 | 1,404,320 |
| 普通话字串表 | 12,894,177 |
| ZIP 文件头与目录 | 9,964 |
| **合计** | **99,152,765** |

本次文件的 SHA-256 为 `c42b8aa6dac21c237bbeb885c5af9b63fc595c5574847a16707fa06a7f14d0a0`。如把 Kaldi 脚本中的 Python 文件一并计入，包内所有 `.py` 文件共 219,888 字节。运行另需 Python、NumPy、Kaldi、OpenFst 及命令行工具。首次准备需要额外临时磁盘空间，双语展开缓存按本机文件去重计 1,659,724,293 字节。100 MB 只约束交付文件。

已有 `hl-asr.pyz` 时，在配好运行环境的仓库根目录执行下列命令。输入应为单声道、16 kHz、16 位 PCM WAV。默认各句独立。只在多段录音来自同一位说话人且允许联合处理时添加 `--same-speaker`。

```sh
P=hl-asr.pyz
W=runs/listen-cache
.venv/bin/python -I "$P" prepare "$W" --jobs 3
.venv/bin/python -I "$P" listen en english.wav --work "$W"
.venv/bin/python -I "$P" listen zh mandarin.wav --work "$W"
.venv/bin/python -I "$P" listen zh part1.wav part2.wav --same-speaker --work "$W"
```

## 复跑

需要保留[扩词版的训练工作区和发音词典](ADAPTED.md#构建和听写)，包括原始对齐、训练特征和说话人变换。以下命令从新的工作区开始。部署后的缓存无法代替训练工作区。

```sh
set -e
D=runs/acoustic-trial
L=runs/adapted/librispeech-lexicon.txt
P="$D/hl-asr.pyz"
W="$D/cache"
.venv/bin/python -m experiments.asr.small_mmi "$D/en" --lang en --updates 4
.venv/bin/python -m experiments.asr.small_mmi_audit "$D/en" --updates 4
.venv/bin/python -m experiments.asr.small_mmi "$D/zh" --lang zh --updates 4
.venv/bin/python -m experiments.asr.small_mmi_audit "$D/zh" --updates 4
.venv/bin/python -m experiments.asr.small_bundle "$P" --lexicon "$L" \
  --mmi "$D/en" --mmi-zh "$D/zh" --refine-zh
.venv/bin/python -I "$P" info
.venv/bin/python -I "$P" prepare "$W"
.venv/bin/python -m experiments.asr.small_eval en --base "$W/kaldi" \
  --split validation --nj 3 --output "$D/validation-en.csv"
.venv/bin/python -m experiments.asr.small_eval zh --base "$W/kaldi" \
  --split validation --nj 3 --blend --output "$D/validation-zh.csv"
```

八轮和十二轮对照使用不同的 `D`，训练和审计均传入对应的 `--updates 8` 或 `--updates 12`。在本机续跑时，先复制并校验已有轮次的输入和日志，再继续四轮。这样三组共享同一份训练候选。确认集和完整测试集沿用[同一套复测命令](ADAPTED.md#复测方法)，将输出目录换成当前的 `D`。
