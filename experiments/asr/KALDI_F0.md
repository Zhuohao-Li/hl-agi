# 普通话 F0 与时长模板的固定重建方法

`kaldi_f0_fit.py` 用 AISHELL-1 训练集的传统 SAT 强制对齐，估计一个 2,116 字节的逐句声调重排参数文件。推理端和重建脚本共享同一份 `kaldi_f0.py`。整个过程无需神经网络、开发集、测试集、外部发音词典或历史试验候选。

## 输入和命令

使用本仓库 [CORPUS.md](CORPUS.md) 的中文 35 分片 `corpus` 训练工作区。已备妥 `context/zh` 的用户可以跳过声学训练。下列命令从已有 `corpus/zh` 的训练特征、LDA 和变换得到所需 SAT 对齐。图编译和评测不在本步骤内。

```sh
.venv/bin/python -m experiments.asr.kaldi_tree zh train --source corpus --name context --sat-only --nj 9
```

默认根目录为 `.cache/kaldi`。训练脚本读取下列文件。

- `env/bin/{copy-feats,copy-int-vector,ali-to-phones}`，用于解压特征和还原每个音素的帧数。
- `context/zh/data/train/{text,utt2spk,utt2dur,feats.scp}`，以及索引中的本地特征档案。16 维分量依次是 13 维 MFCC 和 3 维 Kaldi pitch。
- `context/zh/exp/sat/{num_jobs,phones.txt,final.mdl,ali.*.gz}`，9 个分片必须完整。
- `context/zh/data/lang_dense/{words.txt,phones.txt,L_disambig.fst}`，与运行包完全相同的原始字音图。这里使用图内单一读音，不额外增加字典。

在仓库根目录执行。输出路径应不存在。可以用 `--base` 指定替代根目录。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m experiments.asr.kaldi_f0_fit tone.bin
.venv/bin/python -m pytest -q experiments/asr/test_kaldi_f0_fit.py experiments/asr/test_kaldi_f0.py
```

已验证的环境是 Python 3.12.13、NumPy 2.2.6、Kaldi 5.5.1172。重建脚本固定训练文本 SHA-256、模板样本顺序和最终参数摘要。相同输入下两次运行均逐字节复现。不同软件版本重新计算的特征、SAT 对齐或字音图可能不同。此时脚本报告不一致并拒绝写出，需对新的训练产物单独验证。

## 样本和边界

1. 核对 `small_mmi.ZH_TEXT`。每句去掉空格，SHA-256 前四字节按小端无符号数对 10 取余，保留结果 3 至 9。按 `select()` 中的固定盐值重建早期 2,034 句设计样本，并排除包含这些句子作为子串的训练文本。跳过 `small_mmi.ZH_MISSING` 中已有记录的两个缺失对齐键。
2. 对余下说话人按摘要排序，每三人取一人。每位按录音时长分为三等份，各取 8 条，按固定哈希选择并全局排重。共 113 人、2,712 句。有序键列表的 SHA-256 为 `e36543b0e2701cd623cbdb119e1bce1f9d57169610ee74aa65ead276778c0e94`。无需内部清单。
3. 使用 SAT 的训练对齐，用音素表与字典逐字核对。每个带声调的韵母音素给出一段可测量的帧。发音、长度及数量都必须匹配。推理时仅用当前格的最佳路径获得边界，绝不使用参考对齐。

## 特征和估计量

- 从 CMVN 之前的第 14、15 维取负的发声特征 `v` 和两倍局部相对对数基频 `h`。只把韵母内 `v > 0.25` 计作有效浊音帧。句内至少要有 20 帧。由 `p = 6h / ln(2)` 得到相对半音值，按本句有效帧归一化为 `(p − P50) / clip((P84 − P16) / 2, 1.25, 4)`。P 为百分位数。
- 在每个韵母的 10%、30%、50%、70%、90% 处平滑基频。每帧权重为半宽 30% 的三角窗乘以 `clip((v − 0.25) / 0.3, 0, 1)`，按窗内权重和归一化。空窗回退至线性插值。短音、跳频、覆盖不足由 `measure()` 过滤。模板保留可信度 `q ≥ 0.55` 的韵母。加上第六维 `clip(ln((d+1)/(median(d)+1)), −1, 1)`，其中 d 为韵母帧数，中位数取本句全部韵母。
- 当前字的表面调 t 由 `surface()` 生成。连续两个第三声时，前一个按第二声处理。“不”在第四声前改为第二声。“一”不接在“第”后且后有一至四声时，第四声前改为第二声，其他情况改为第四声。左右邻调 a、b 使用原始字典调，停顿至少 5 帧或达到边界时取 0。1 至 4 表示四声，5 表示轻声。
- 共计 31,986 个可靠观测，按表面调 1 至 5 分别为 7,612、8,361、3,661、11,384、968。每个观测 x 是五个采样值和一个相对时长。对每类 t 计算均值 μ[t]。对左侧 s=0 和右侧 s=1，邻调 u 分别取 a 和 b，计算平滑残差 `C[s,t,u] = Σ(x − μ[t]) / (N[s,t,u] + 100)`。求和只取对应组。空组为零。
- 令 `z = x − μ[t] − C[0,t,a] − C[1,t,b]`，`S = Σ(zzᵀ)/31986`。所有调共享精度矩阵 `P = inverse(0.9 S + 0.1 diag(diag(S)) + 0.005 I)`。以上均以双精度计算，最后存为小端单精度。

## 文件与部署

文件头是 ASCII `F0M1`，依次附 `words.txt`、`phones.txt`、`L_disambig.fst` 各自 32 字节的 SHA-256 原始摘要。随后按 C 行主序依次存 μ 的 `6×6`、C 的 `2×6×6×6`、P 的 `6×6`。共 100 字节文件头与 504 个浮点数，SHA-256 为 `a613aff23c0b5f9dcac03ebef6a82040caee77c792d42e853bdf873453e0bbb1`。

推理只比较同一无调音节的不同声调。设 `L = −0.5 zᵀ P z`，原 MBR 首选和候选的后验为 p₀、p₁。新分数为 `ln(p₁/p₀) + 0.4375 s`，其中 `s = clip(q(L₁ − L₀), −4, 4)`。首选得分为 0，替代项需严格胜出。使用前八个候选中的非空读音，后验比至少 1/8，韵母至少 7 帧、其中有效浊音至少 5 帧，且 q 至少为 0.5。距离、邻调和变调均按未改写的首选序列确定。词典不唯一、对齐不足或无可用音高时不改写。

固定代码系数 0.4375 的来源是另外 678 条 AISHELL-1 训练录音中的 411 个有方向候选。每次只替换一个字，忽略编辑距离不变的替换。若替换降低编辑距离则 y=1，否则 y=0。令 `p = p₁/(p₁+p₀)`。一次带正则项的 Fisher 更新得到充分统计量 `A = Σ((y−p)s) = 89.25046839881537`，`B = Σ(p(1−p)s²) = 194.19396464024493`。计算 `round(32 × clip(A/(B+16), 0, 0.5))/32` 即可还原该常数。这个系数不写入参数文件，重建脚本无需另跑这批录音，亦不重估系数。

[开发集复核方案](HL-ABLATIONS.md#独立开发复核方案)固定在普通话单树、逐句适配和稀疏语言表上。训练和离线评测代码不进入分发包。

## 准备独立的 2,400 条开发录音

保留 AISHELL-1 的开发分片原始顺序，按[固定的抽样规则](kaldi_tone_dev.py)从每位说话人中按时长分层抽取。准备步骤只读录音和元数据。五份输入共 2,085,611,836 字节，准备程序先核对每个分片的长度和 SHA-256。重复使用已经准备好的目录时，会复核完整的录音编号、时长和 PCM 内容。

```sh
set -e
D=runs/tone-check
mkdir -p "$D"
URL=https://huggingface.co/datasets/knoveleng/aishell1-mandarin/resolve/c6dde006238091dc7c81cf5888208140bba33cba/data
curl -fL --retry 5 -C - "$URL/validation-0000[0-4]-of-00005.parquet" -o "$D/dev-#1.parquet"
uv run --no-project --python 3.12 --with pyarrow==21.0.0 \
  python -m experiments.asr.kaldi_tone_dev "$D"
```

已有 [AISHELL-1 训练缓存](CORPUS.md)和此前[两个开发组](kaldi_confirm.py)时，增加 `--audit` 比较录音编号、PCM 和训练说话人。实测 2,400 条共 174,245,688 个采样点，均与 119,753 条训练侧录音及 156 条旧开发录音无相同 ID 或 PCM。40 位开发说话人与训练集没有交集。两批开发录音的说话人相同。

## 在同一批候选上比较

使用同一源码版本制作的[单树原生包](COMPACT.md#把语音工具装进同一个文件)，保留 `--single-zh --sparse-zh --refine-zh` 和 57,500 个高斯分量。对照包不带声调模板。以下命令假设已按前述步骤生成 `tone.bin` 和开发录音。若已准备缓存，可跳过 `prepare`。

```sh
set -e
D=runs/tone-check
P=runs/compact/asr.pyz
W=runs/compact/cache
.venv/bin/python -I "$P" prepare "$W"
uv run --no-project --python 3.12 --with pyarrow==21.0.0 --with numpy==2.2.6 \
  python -m experiments.asr.kaldi_tone_eval \
  "$D" "$P" "$W" tone.bin "$D/contrast.csv" --jobs 4
```

[复核程序](kaldi_tone_eval.py)为每条录音单独提取特征，并用匿名编号分配独立的说话人变换。用原声学模型产生的路径做两次候选选择。只有适配通过时才允许声调规则改变结果。先确认不加声调时两次读取后验的输出逐字相同，再对两份完整预测计分。已完成搜索后可用同样的并发数、不同的输出文件名及 `--reuse` 复算。复用前会核对原始语音、特征、模型、词格和说话人变换。
