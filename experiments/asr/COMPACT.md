# 双语 ASR 的压缩与复测

指定英语或普通话后输入 16 kHz 单声道 PCM16 WAV。两种语言都用 GMM-HMM 声学模型和有限状态搜索图。训练语音、发音词典及文本用于估计参数。推理只读取本地程序、从程序生成的文件和待识别的录音，不调用神经网络或在线服务。

用 [HL](https://trinkle23897.github.io/beating-neural-nets/#zh-hl) 改进程序时，先定位错误出现在哪一环。正确词在搜索时就被剪掉，重排无法找回。候选中已经有正确词时，才适合改打分。固定开发录音，分别检查搜索覆盖、候选排序和最终编辑距离。训练帧误差或候选中的理想最小错词数只用于筛选想法。

## 体积口径

50 MB 和 10 MB 分别要求整个文件严格小于 50,000,000 和 10,000,000 字节。[打包器](small_bundle.py)以 `--max-bytes` 检查最终文件，超限时保留原输出。两种语言共享一个 `.pyz`。Python 源码原样存放。所有模型参数、发音词典、配置、配套脚本和 ZIP 目录均计入，不再套一层 ZIP 压缩。

主机另需 [Python、NumPy、Kaldi、OpenFst 和脚本工具](KALDI.md)。模型首次使用时从包内参数生成较大的搜索图，编译时还要临时空间。分发体积、展开后的文件大小、进程内存是三个不同指标。[缓存核验](small_assets.py)按文件实际长度统计，硬链接只算一次，记录内部符号链接的目标。它不测进程峰值内存。

## 哪些表可以由规则恢复

| 数据 | 恢复方法 | 代价 |
| --- | --- | --- |
| [英文词序](small_en.py) | 用一元分数排序，句首继承句尾频率，同分按词号排序 | 省去 42,124 项排列。相同词组和分数可用不同的内部状态地址表示 |
| [词典和首轮图](small_graph_storage.py) | 从扩展词典还原基础发音，按词序重建同音消歧符号。普通话首轮图复用重排表中的三元组编号 | 节省重复词和历史，要求词表和词号完全一致 |
| [英文长短语](small_en_entropy.py) | 由短历史预测成本，再存差值。小包可先剪到较大的候选表，重估回退概率后再剪一次 | 删掉的短语退回短上下文，可能改变用词 |
| [英文首轮搜索](small_graph_compact.py) | 从重排表派生三元图。可借用词类和已有的一元分数，给短语末尾留出搜索机会 | 省去一张独立的图，候选覆盖会变化 |
| [英文候选](kaldi_tiny.py) | 共享 160 个词类，频繁词额外记录左右邻词偏好。远处词义用八个方向的有符号四位系数表示 | 词类相近的词仍可能混淆 |
| [普通话长词组](small_zh_prior_fit.py) | 比较词组与短后缀的概率差，优先保留出现多且信息增益高的项。删掉的概率质量[重新分给短历史](small_zh_prior.py) | 常用搭配更容易保留，低频表达可能退化 |
| [双份声学参数](small_lattice.py) | 状态内按混合权重分配精度，旋转坐标后按八维点阵量化。由适配模型预测对齐模型，存残差 | 量化会改变声学打分。模型降噪需用实际录音检验 |
| [可选高斯合并](small_merge.py) | 同一状态内按两份模型的合并损失分配名额，保持均值、二阶矩、状态编号与转移结构 | 有损。成熟的小模型可能更适合保留全部分量 |

## 本地听写

从仓库根目录运行。以下示例假定程序位于 `runs/compact/asr.pyz`，使用新建的缓存目录。默认每条 WAV 单独估计说话人变换。若指定 `--same-speaker`，会使用同一批其他录音，需单列结果。

```sh
set -e
D=runs/compact
P="$D/asr.pyz"
W="$D/cache"
.venv/bin/python -I "$P" info
.venv/bin/python -I "$P" prepare "$W"
.venv/bin/python -I "$P" verify "$W"
.venv/bin/python -I "$P" listen en english.wav --work "$W"
.venv/bin/python -I "$P" listen zh mandarin.wav --work "$W"
```

`info` 输出各类分发字节数，`verify` 重算整个缓存的摘要与字节数。模型只需展开一次。只听一种语言时，可在 `prepare` 末尾加 `--lang en` 或 `--lang zh`。如果省略 `--work`，单次调用会临时构图，结束后清除该次构图目录。

## 同口径对照

用[完整评测步骤](OFFICIAL.md#复现全集及盲测对照)准备两组官方语音与特征。每个版本使用独立的搜索目录。以下命令沿用[原双语包](BILINGUAL.md)的特征。每条录音独立估计适配变换。声学输入、图、模型和词格的校验记录保存在搜索目录，输出 CSV 只存计数与摘要。

```sh
for lang in en zh
do
  .venv/bin/python -m experiments.asr.small_eval "$lang" \
    --split official --package "$P" --base "$W/kaldi" --nj 8 \
    --work "$D/search-$lang" --output "$D/$lang.csv" \
    --histogram "$D/$lang-hist.csv"
  .venv/bin/python -m experiments.asr.small_tradeoff "$lang" \
    "$D/$lang.csv" "$D/$lang-hist.csv" --budget 50000000
done
```

10 MB 版本将最后的预算改成 `10000000`。要复测旧包，使用对应的源码版本。[评测入口](small_eval.py)核对包、源码和已准备的语种，自动选择普通话单模型或双模型。支持 `verify` 的版本还会核对展开后的参数与脚本。

另一组实验在 `small_eval` 加 `--per-wav` 并更换输出目录。它每条录音重新启动 MFCC 和普通话音高提取器，匹配逐次调用 `listen` 时的抖动和音高处理。两边都要用这一选项，再给 `small_tradeoff` 加 `--against` 和对应的逐 WAV 基线 CSV。不能把特征处理差异归因于压缩。

[统计脚本](small_tradeoff.py)按参考词数或字数计算总错误率，同时给出句均错误率、完全正确的句数和 10,000 次按说话人配对重抽样的降幅区间。正降幅表示新包错误更少。`all` 是全部录音，`new` 排除早期已使用过的 390 条录音。英文 2,620 句中有 2,230 句属于该子集，普通话 7,176 句中有 6,786 句。这个分组沿用仓库既有划分。
