# 固定解码图，更新声学模型

在[扩词版](ADAPTED.md)上检查英文错词时，我们想区分两个因素。词典不足会让有些单词根本进不了候选。即使正确单词已经在词典里，相近发音也会让声学模型选错。这个实验保持词典、语言表、特征、初次识别模型和候选重排不变，只更新说话人适配后的高斯混合模型。

## 训练方法

训练集有文字标注。先固定每条训练录音与正确读音的对齐，再用较宽松的一元语言模型搜索容易混淆的路径。Boosted MMI 提高发音错误的竞争路径在训练时的权重，通过扩展 Baum–Welch 算法调整高斯均值、方差和混合权重。更新的目标是拉开正确路径和这些竞争路径的分数差距。所有估计都用传统 GMM-HMM 完成。

部署时只留下更新过的参数。为复用原图，[导出代码](small_mmi.py)检查决策树、特征投影和状态转移，恢复文本转换前精确的转移代价。打包时再核对首轮模型和导出字节。训练候选格与训练语音都不进入交付包。

[训练审计](small_mmi_audit.py)逐分片检查训练键、成功和失败的搜索、每轮统计量的帧数和最终模型。搜索失败只允许发生在生成训练候选格时，后续每轮都要完整使用成功的部分。评测时任何漏句都会中止计分。

## 英文开发集

训练使用 LibriSpeech train-clean-100。28,413 条对齐录音中有 2 条搜索没有到达终态，编号为 `1235-021002` 和 `4088-013591`。每轮实际使用 28,411 条、36,009,291 帧。训练时搜索参数为 beam 8、lattice beam 4、最多 1,250 个活跃状态、boost 0.05。

| 模型 | 120 句逐句错词 / 2,564 | 120 句同人三句错词 / 2,564 | 另 36 句逐句错词 / 697 |
| --- | ---: | ---: | ---: |
| [扩词版](expanded-confirm-en.csv) | 253 | 234 | 56 |
| [四轮更新](mmi4-confirm-en.csv) | 232 | 217 | 50 |

两组都来自 dev-clean，参与选择模型。120 句来自 40 位读者。逐句条件下，四轮更新比扩词版少错 21 词，19 人改善，13 人持平，8 人退步。各配对 CSV 的 `previous` 列始终是[最初小包](SMALL.md)的逐句结果，比较相邻版本要按相同录音取同名列。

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
.venv/bin/python -m experiments.asr.small_bundle "$P" --lexicon "$L" --mmi "$D/en"
.venv/bin/python -I "$P" info
.venv/bin/python -I "$P" prepare "$W"
.venv/bin/python -m experiments.asr.small_eval en --base "$W/kaldi" \
  --split validation --nj 3 --output "$D/validation-en.csv"
```

八轮对照使用不同的 `D`，训练和审计均传入 `--updates 8`。在本机续跑时，先复制并校验前四轮的输入和日志，再从第 5 轮继续。这样两组共享同一份训练候选。确认集和完整测试集沿用[同一套复测命令](ADAPTED.md#复测方法)，将输出目录换成当前的 `D`。
