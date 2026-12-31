# 英文逐句重排实验

目标是在 [LibriSpeech](https://www.openslr.org/12/) test-clean 的 52,576 个词中最多错 4,206 个。按句独立做归一化、说话人适配和决策，再用总编辑距离除以总参考词数。[上一版](BILINGUAL.md)错了 4,804 个词。开发时先固定声学候选，测替换语言表或重排规则带来的差异。换声学参数时重新搜索。

## 开发集

按读者将 dev-clean 的剩余录音做确定性划分。顺序取决于录音 ID 的散列。各组之间没有相同录音，共用同一批 40 位读者。解码器只能读取匿名编号和声学输入，计分时才连接原始编号和参考文本。

| 分组 | 录音 | 参考词 | 用途 |
| --- | ---: | ---: | --- |
| practice | 636 | 13,271 | 旧版已用过的开发录音，用于设计和调参 |
| probe | 413 | 8,089 | 看规则能否推广到新录音 |
| select | 612 | 12,313 | 选择组合方案 |
| reserve | 1,042 | 20,729 | 冻结后检验 |

先按[上一版构建步骤](BILINGUAL.md#构建和听写)准备双语包和运行环境。以下命令使用预先生成的 Kaldi 工作区。LibriSpeech © 2014 Vassil Panayotov，CC BY 4.0。数据来自 [OpenSLR 镜像的固定版本](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean)。

```sh
set -e
D=runs/english-hl
mkdir -p "$D"
URL=https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean
curl -fL "$URL/validation/0000.parquet" -o "$D/dev.parquet"
uv run --with pyarrow==19.0.1 --with soundfile==0.13.1 \
  python -m experiments.asr.kaldi_clean_dev "$D/dev.parquet" "$D" probe --jobs 2
.venv/bin/python -m experiments.asr.kaldi_clean_eval \
  runs/acoustic-trial/bilingual-cache/kaldi "$D" probe "$D/search" \
  --jobs 2 --output "$D/base.csv"
```

只改重排时，用相同的工作目录和任务数，指定新的还原目录、输出文件和 `--stage score`。复用候选前会核对语音特征、声学模型、解码图、适配变换和所有候选格的摘要。

## 扩大声学估计数据

先完成 [train-clean-100、deep/en 与扩展英文图](CORPUS.md)的构建。保留原先去掉开发说话人 460 的 28,413 句。新增 48 个训练分片，每片先验证 [SHA-256](libri-360.sha256)，再转为 16 kHz 单声道 PCM。打包前不再需要这些录音。

```sh
mkdir -p "$D/shards"
curl -fL --retry 5 -C - "$URL/train.360/[0000-0047].parquet" -o "$D/shards/#1.parquet"
uv run --with pyarrow==19.0.1 --with soundfile==0.13.1 \
  python -m experiments.asr.libri_360 "$D/shards" "$D/audio"
.venv/bin/python -m experiments.asr.kaldi_clean_fit all --jobs 11 \
  --audio "$D/audio" --lexicon runs/adapted/librispeech-lexicon.txt
```

原始分片共 23,220,109,813 字节，新增 WAV 约 42 GB，另需空间保存中间特征和对齐。中断后可从第一个未转完的分片 `--first N` 继续。声学任务可按 `prepare`、`features`、`align`、`fit`、`graph` 分步执行。

两组训练音频的 PCM 摘要及说话人无交集。合并后 132,427 句、1,171 位读者、463.78 小时，转写有 4,580,433 个词。词典沿用原主发音，按 CMUdict、OpenSLR 11、拼写规则的顺序补足训练中出现的新词。19 个常用词允许第二读法，两本词典都支持该发音时才加路径。部署解码图保留原词序和音素编号。用原 LDA 投影强制对齐，随后重建三音素树，估计最多 100,000 个高斯分量。普通话模型独立于这套流程。

## 无损压缩对照

在旧版双语构建命令上追加 `--english-entropy --english-bytes 34000000`。已量化的词组分数和回退权重保持不变。编码器先按较短历史的条件概率给后继词编号，再按差分、概率和分支数对整数符号做熵编码。解码只依赖包内数据。

在同一份旧版词表上，英文重排种子从 46,368,668 字节降到 33,809,618 字节。两种编码重建出的基础 G.carpa 的 SHA-256 都是 `6f28354e3ec6f56e1445285fd8b3a9f83a168173bae5fd6fa048a7081a479389`。三份声学参数按同一状态内的整数均值预测并保存残差，普通话语言表按较短上下文的分支数重排。后四项合计再节省 6,009,552 字节，计入新增源码后以最终 pyz 大小为准。

## 固定 100 小时声学数据，比较候选重排

按[原文的 HL 思路](https://trinkle23897.github.io/beating-neural-nets/)把语音知识写成可审计的规则，数据负责估计代价。候选格保留了不同的断词和发音路径。重排分三步。

1. 把每条弧展开到唯一的前三词历史。用声学、发音、词形、词频和四阶回退代价等 17 项修正弧分数，再按预期词错误最小化决策。权重由 practice 上每句最多 64 条候选之间的差异做加权岭回归得到。拟合时加入第 18 项整体编辑风险，部署只需前 17 个数。[拟合代码](kaldi_calibration_fit.py)检查 636 条参考文本的摘要。
2. 用初次决策中连续元音字母组的数量估计语速，每秒至少 4 组时将适配前后的候选格按 1 比 4 混合。没有成功估计适配变换的短句走原回退路径。全程只用当前音频。
3. 在后验接近的候选间，检查替换词和其后三词的词类转移概率。高频功能词单独成类，其余词按训练语料左右近邻分组，共 160 类。再检查同句中距离 2 至 12 词的共现证据。语义表从 [OpenSLR 11](https://www.openslr.org/11/) 训练文本的远距离词对计数求主成分，每词保留 16 个有符号字节。无神经网络。

[逐句错误数](english-hl-probe.csv)记录 413 句、8,089 个参考词的开发实验。表中第二列明确比较起点，改变声学参数后重新生成候选。

| 列 | 比较起点和改动 | 错词 | WER |
| --- | --- | ---: | ---: |
| v5 | 上一版双语包，4 轮 bMMI | 719 | 8.8886% |
| arc_fast | v5 加弧校准和语速判断 | 700 | 8.6537% |
| class100 | arc_fast 加词类转移 | 690 | 8.5301% |
| smbr | v5 单独增加一轮状态级最小贝叶斯风险估计 | 691 | 8.5425% |
| phrases | smbr 加前三步中的弧校准、语速、100 小时词类计数，以及 3,900 万条二至四元词组 | 672 | 8.3076% |
| topic | phrases 换用 460 小时训练转写估计词类转移，加同句语义 | 659 | 8.1469% |
| extended | topic 扩充稀有词上下文，允许等音的分词和合词 | 654 | 8.0851% |

从 v5 到 extended，27 位读者的错词数减少，4 位不变，9 位增加。按读者成对重采样 10,000 次，WER 降幅的 95% 分位区间为 0.38 至 1.19 个百分点。这里多次比较过方案，区间仅用于描述样本差异。要在这组录音上低于 8%，最多允许错 647 个词。正式测试集单独评估。

### 复跑 extended

先完成上面的训练文本准备和[上一版双语训练](BILINGUAL.md#构建和听写)。此处只用 460 小时的转写估计词类转移，声学估计沿用 100 小时的分母格。共现计数需要 C++17 和 zlib。训练文本的 [MD5](https://www.openslr.org/resources/11/checksum.md5) 为 `c83c64c726a1aedfe65f80aa311de402`。

```sh
D=runs/english-hl
A=runs/acoustic-trial
.venv/bin/python -m experiments.asr.small_smbr "$A/en" "$D/smbr" --jobs 4
curl -fL --retry 5 -C - https://www.openslr.org/resources/11/librispeech-lm-norm.txt.gz \
  -o "$D/librispeech-lm-norm.txt.gz"
.venv/bin/python -m experiments.asr.small_bundle "$D/probe.pyz" \
  --lexicon runs/adapted/librispeech-lexicon.txt \
  --mmi "$D/smbr" --mmi-zh "$A/zh" --refine-zh \
  --english-predictive --english-bytes 48000000 --extended-pairs \
  --calibrate-en fast --english-syntax --syntax-hours 460 \
  --english-topic "$D/librispeech-lm-norm.txt.gz"
.venv/bin/python -I "$D/probe.pyz" prepare "$D/cache" --jobs 2
.venv/bin/python -m experiments.asr.kaldi_clean_eval \
  "$D/cache/kaldi" "$D" probe "$D/smbr-search" --jobs 2 --output "$D/extended.csv"
.venv/bin/python -m experiments.asr.kaldi_clean_compare probe \
  --run v5 "$D/base.csv" --run extended "$D/extended.csv"
```

### 实际交付大小与还原验证

按上面的 extended 配置，从 [`c9000b1`](https://github.com/Zhuohao-Li/hl-agi/commit/c9000b1) 的源码重建一个独立的双语 ZIP 应用。SHA-256 为 `560b9c813d9abe2b373ef4e9c2fb9168acb1ab8b83dcea6a5bc979d7ba0ae0e3`。下表按包内存储的实际字节计，训练语料、旧工作区和搜索缓存均不参与部署。

| 内容 | 字节 |
| --- | ---: |
| 应用 Python 源码 | 273,533 |
| 配套脚本、配置和许可 | 142,210 |
| 双语声学模型和说话人适配 | 28,644,584 |
| 英文词典、初始图、补充搭配、词类与共现 | 13,137,450 |
| 英文词组与回退代价 | 46,362,735 |
| 普通话图与词典 | 522,348 |
| 普通话字级语言模型 | 9,078,868 |
| ZIP 目录与封装 | 11,570 |
| **总计** | **98,173,298** |

用 Python 隔离模式从此包重新生成三张搜索图，普通话两路声学、解码图和语言模型共 49 个文件与上一版逐字节一致。重新检查英文搜索摘要后，用还原出的模型重排，413 句的输出词数和错误数与分步实验逐项相同。另各用一段中英文 WAV 运行 `listen`，英文输出与该句的开发评测一致，普通话输出与上一版一致。

上限按单个分发文件的十进制字节数计算。本机展开两种语言后，去重的缓存文件合计 1,825,178,590 字节。Python、NumPy、Kaldi、OpenFst 和系统工具由主机提供。初次构图需要更多临时空间。

### 说话人适配如何影响候选选择

在同一批 413 句上固定 100 小时声学参数、词典、弧校准和词类重排，交叉比较两种说话人适配和两种候选混合方式。[逐句结果](english-hl-basis.csv)只记录编辑次数和参考长度。每次只给解码器一条录音的信息。常用 WER 按总错词数除以总词数计算。句均 WER 先对每条录音计算错误率再等权平均，短句影响更大。

| 适配依据 | 候选 | 错词 | WER | 句均 WER | 整句全对 |
| --- | --- | ---: | ---: | ---: | ---: |
| 变换幅度 | 快读混合 | 654 | 8.0851% | 8.7579% | 172 |
| 变换幅度 | 仅适配后 | 660 | 8.1592% | 8.8391% | 172 |
| 声学似然曲率 | 快读混合 | 648 | 8.0109% | 8.6043% | 174 |
| 声学似然曲率 | 仅适配后 | 644 | 7.9614% | 8.5863% | 177 |

[新方法](kaldi_basis_fit.py)用训练 GMM 的均值、方差和分量权重，估算说话人变换对声学似然的影响。给每个绑定状态相同的先验权重，计入仿射变换的对数行列式项，在这个度量下挑选 80 个方向。每个方向仍用 1,640 个有符号字节，另存 80 个缩放系数和 4 字节版本标记，英文适配数据合计 131,524 字节。推理时不再需要训练录音。

最后一行比第一行少错 10 词。40 位读者中 16 人改善、14 人不变、10 人退步。按读者配对重抽样 10,000 次，降幅的描述性 95% 区间为 −0.20 到 0.45 个百分点。这里比较过多项规则，不能据此断言正式测试已达标。

复现时沿用上面的 extended 构建命令。后两行加 `--english-curvature`，第二和第四行将 `--calibrate-en fast` 改为 `--calibrate-en single`。每种配置使用独立的包和还原目录。只在同一种适配方法内用 `--stage score` 复用第一次解码的结果。

### 在另一组 612 句上验证

将上面的准备、识别和比较命令中的 `probe` 改为 `select`。使用相同的四组配置和 100 小时声学模型。[逐句计数](english-hl-select.csv)对应 40 位老读者的新录音。

| 适配依据 | 候选 | 错词 / 12,313 | WER | 句均 WER | 整句全对 |
| --- | --- | ---: | ---: | ---: | ---: |
| 变换幅度 | 快读混合 | 938 | 7.6180% | 8.1068% | 244 |
| 变换幅度 | 仅适配后 | 936 | 7.6017% | 8.0829% | 247 |
| 声学似然曲率 | 快读混合 | 927 | 7.5286% | 7.9570% | 246 |
| 声学似然曲率 | 仅适配后 | 925 | 7.5124% | 7.9739% | 250 |

合并两组 1,025 句后，按总词数计，最后一行从首行的 1,592 错降到 1,569 错，WER 为 7.6904%，整句全对从 416 句增到 427 句。句均 WER 仍为 8.2206%。40 位读者中 17 人改善、8 人不变、15 人退步。把同一读者的两组结果一起重抽样，降幅的描述性 95% 区间为 −0.0254 到 0.2554 个百分点。后续优先测试只用适配后候选的方案，它省去了快读录音的第二次语言模型重排。

### 用后一个词检查前一个词

四元语言模型从左往右打分。增加一条相反方向的线索，检查某个高频词前面通常出现什么词类。例如，改选中间的候选词会改变它和左邻的搭配，也会改变右邻前面的词类。两个位置都要重算。

[统计程序](kaldi_previous_fit.py)复用同一份 OpenSLR 11 训练文本中的词序，遇到句界就停止配对。对最频繁的 4,096 个词，统计前一个词属于 160 类中每一类的次数。以该词自身所属类别的分布平滑，保留每个词相对于类别的对数概率差，避免把一般语法偏好算两次。表中每个分数占一个有符号字节。解码时将两个位置的修正加到已有语法分数里，统一乘以 1/4。没有新录音或说话人历史参与打分。

在上文的 `--english-curvature --calibrate-en single` 配置中加 `--english-previous`。保留 `--english-topic` 及其训练文件参数，重建后可以直接对同一批候选调用 `--stage score`。两份逐句表中的 `previous` 列对应此项。使用 460 小时的词类统计，`previous.bin` 为 339,128 字节，SHA-256 为 `2af7c32360694b7aada351ed89f16c1c3988b77fc247368197021cf4e4f42188`。

| 录音 | 原错词数 | 重排后 | WER | 句均 WER | 整句全对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [probe](english-hl-basis.csv) | 644 | 643 | 7.9491% | 8.5822% | 176 / 413 |
| [select](english-hl-select.csv) | 925 | 916 | 7.4393% | 7.9124% | 256 / 612 |
| 合计 | 1,569 | 1,559 | 7.6414% | 8.1823% | 432 / 1,025 |

按读者配对重抽样，降幅的描述性 95% 区间为 −0.0347 到 0.1398 个百分点。至多 10 个词的 272 句共 1,871 词，前后都错了 173 词。现有证据中，净改善都来自更长的句子。

### 单条听写和批量提取的区别

上表中每条录音单独估计均值、方差和说话人变换。为和旧版进行配对比较，仍沿用原来的特征文件。Kaldi 在计算 MFCC 时会加微小随机扰动，同一进程中先读过的录音会改变后续扰动。要让每段 WAV 与单独调用 `listen` 采用相同的初始状态，可另建工作目录，在 `kaldi_clean_eval` 或 `small_eval en` 的命令上加 `--per-wav`。此选项只接受本地 WAV，每条录音都启动新的 MFCC 进程，再按各自的说话人键单独计算 CMVN。复用时也要带上该选项，程序会核验音频、配置、分组和特征存档。正式测试加 `--histogram 文件名.csv` 可同时得到逐句编辑次数的分布。

### 有多少词还能靠重排救回来

只在开发阶段检查。先从封存的搜索结果复跑识别，保存每个位置的候选和后验概率。快读时用混合后的后验替换原先那份。离开解码工作区后才读参考文字，允许对每个位置单独选词。空选项表示不输出词。动态规划在所有允许的组合里找最小编辑距离。

```sh
.venv/bin/python -m experiments.asr.kaldi_clean_coverage \
  "$D/cache/kaldi" "$D" probe "$D/smbr-search"
```

extended 的 413 句有 247 句触发快读合并，42 个参考词次在词表之外。直接选择每个位置概率最高的词会错 675 词，实际语法与共现规则把它降到 654 词。如果事后用答案在每个位置的前 2、3、5 个候选中选择，至少还会错 337、248、195 词。允许所有正概率候选时还会错 162 词。限定只能替换已有词、保持空位不变时还会错 275 词。这些组合可以跨越原词格的不同路径，仅用于估计重排空间，不能作识别成绩。

### 重估弧校准系数

要从原始开发集重估 17 个系数，将上文准备数据和搜索两条命令中的 `probe` 改成 `practice`，以 v5 的缓存执行 `--stage decode`，将工作目录换为 `"$D/old-practice"`。再运行下列命令。

```sh
.venv/bin/python -m experiments.asr.kaldi_calibration_fit \
  --from-search "$A/bilingual-cache/kaldi" "$D" "$D/old-practice"
```

## 从训练录音估计换词和增删词的代价

发音含混时，候选里常有一个空位。例如某个很短的词只得到了部分路径支持，其他路径认为这里应当留空。原有词类重排只在两个实词间比较。现在让实词和空位也能竞争，单独估计这两种比较需要的修正量。

[重排代码](kaldi_margin.py)固定原始的逐位置首选序列。每次只换一个位置，计算当前词及后面最多三个词的四元打分变化。空位本身不收语言模型代价。后验概率、短历史的回退代价、词类、读音长度、相邻位置和全句的置信度共同参与打分。所有修改同时生效，一次改词不会改变下一次比较的上下文。两组各 26 个单精度浮点数，加上版本号共 212 字节。代码另外计入完整包。

[抽样程序](kaldi_rank_sample.py)从 train-clean-360 的 921 位读者中，每人先按录音编号的散列选 4 条，再从剩余录音中选最短的 2 条。后者合计 1,842 句、14,723 词。100 小时声学估计没有使用这些读者。460 小时词类转移统计可以使用他们的训练文本。拟合后的系数也可用于 460 小时声学模型，届时这些人已属于声学训练集。

[拟合程序](kaldi_margin_fit.py)先封存逐句搜索，再核对图、特征、变换、候选格和匿名编号对应的训练文字。在同一份候选上替换一个位置，用整句编辑距离判断哪一方更好。平局不参与估计。以手写的后验对数比和语言分数为起点，按候选对的后验质量加权，做带二次惩罚的逻辑回归。没有拟合词号、说话人或句子专属的参数。

短句中有 13 句没有触发说话人适配。这些录音保留原识别结果，参与全部计分，不参与适配后候选的拟合。按读者分五折，下面每一折的系数仅由其他四折估计。此处比较过特征组合，只用于选择规则。

| 折 | 录音 | 参考词 | 原始错词 | 修正后错词 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 366 | 2,869 | 274 | 270 |
| 1 | 382 | 3,107 | 305 | 292 |
| 2 | 372 | 3,024 | 288 | 271 |
| 3 | 382 | 2,948 | 300 | 288 |
| 4 | 340 | 2,775 | 264 | 254 |
| 合计 | 1,842 | 14,723 | 1,431 | 1,375 |

按上文的 100 小时声学模型构建 extended，使用 `--english-curvature --calibrate-en single`，保留 `--english-syntax --syntax-hours 460 --english-topic` 及其参数。此阶段不加 `--english-previous` 或 `--english-margin`。以下用 `curve-cache` 表示该包展开后的目录。另需上文的 460 小时训练语音和 MFCC 缓存。训练时可以从保存好的候选重新拟合，将 `--stage both` 改为 `--stage fit` 并使用新的输出文件名。

```sh
D=runs/english-hl
.venv/bin/python -m experiments.asr.kaldi_rank_sample "$D/audio" "$D/short" --short
.venv/bin/python -m experiments.asr.kaldi_margin_fit \
  "$D/curve-cache/kaldi" "$D/short.bin" --stage both --jobs 1 \
  --source "$D/short" "$D/short-search"
```

此配置的 `short.bin` SHA-256 为 `0e4c82cbf0a49509a3f94b91de02829f88aa621e6174ffef28ac6b1bec686946`。重新打包时指定 `--english-margin "$D/short.bin"`。听写不需要这些训练目录。

### 固定原始候选后复测

用上面的 212 字节系数，在原 100 小时声学模型和 3,900 万条短语上重跑整条重排流程。两组均在上文 `curve_single` 的基础上只增加 `--english-margin`，沿用原始搜索。表内的 `short_margin` 只保留逐句编辑次数。按 40 位读者重抽样的 WER 降幅区间都包含零。

| 开发录音 | 修正前错词 | 修正后错词 | 修正后 WER | 修正后句均 WER | 整句全对 | 降幅的 95% 区间，百分点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [probe](english-hl-basis.csv) | 644 | 628 | 7.7636% | 8.2626% | 177 / 413 | −0.0669 至 0.4616 |
| [select](english-hl-select.csv) | 925 | 909 | 7.3824% | 7.9561% | 259 / 612 | −0.0985 至 0.3607 |

缩小语言模型后，候选、回退代价和后验都会改变。[压缩包的对照](COMPACT.md)需要从各自的声学输入重新生成候选。

## 给小词表的回退规则估计八个系数

[小包](COMPACT.md)删去大量低频英文搭配。若两词都很常见，却没有记录它们连在一起的概率，这个缺失本身有信息。另一种情况是生僻词很少出现，这时可以多参考左右词的语法类别。用三个系数分别处理只匹配到一个词、两个词和更长短语的情况，剩下五个系数处理常用邻词、单词回退、缺失常用词对和词类三元组。

[拟合程序](kaldi_tiny_calibration_fit.py)使用上文 train-clean-360 的 1,842 条短录音。固定 100 小时声学树和原来的 17 个弧权重。每句先加入小包的词类回退分数，再取至多 64 条路径。取到的 74,302 条路径中有 74,110 条来自启用说话人适配的 1,829 句。用路径编辑距离扣除当前后验预测的错误数，按句中心化，再解带正则项的线性方程。整句的期望错误数只在拟合时参与计算。最后把每项变化换算成对语言打分的修正，保留三位小数。部署只用这八个常数，词类和邻词表的维度保持不变。

在这 1,829 句上按读者分五折，用完整词格重排。只重估原有的 17 项时，错词从 1,727 增到 1,736。保留这 17 项、另估八个系数时，五折各少错 4、7、12、14、3 个词，共降至 1,687。这些折用于比较规则。未触发适配的 13 句在正式计分时始终保留。

锁定八项后，固定声学候选，在[开发组 probe](english-hl-tiny.csv)复核。这次比较只改变词格上的语言打分。34 句少错，27 句多错。按 40 位读者成对重采样，WER 降幅的 95% 描述性区间为 −0.1040 至 0.3919 个百分点，仍包含零。

| 小包重排 | 错词 / 8,089 | WER | 句均 WER | 全对 / 413 |
| --- | ---: | ---: | ---: | ---: |
| 原常用词回退 | 808 | 9.9889% | 10.3590% | 151 |
| 另加八项 | 797 | 9.8529% | 10.2746% | 159 |

按上文准备好训练材料与 `short` 后，以下命令构建用于估计八个系数的模型。已有封存的 `tiny-search` 时，去掉最后一条命令的 `--jobs 2` 可直接复算。

```sh
set -e
D=runs/english-hl
A=runs/acoustic-trial
.venv/bin/python -m experiments.asr.small_bundle "$D/common.pyz" \
  --max-bytes 10000000 --lexicon runs/adapted/librispeech-lexicon.txt \
  --mmi "$D/smbr" --mmi-zh "$A/zh" --refine-zh --single-zh --sparse-zh \
  --english-cascade --english-bytes 2000000 --english-grammar shared \
  --calibrate-en single --english-common --english-class-topic \
  --english-class-lm "$D/librispeech-lm-norm.txt.gz" --syntax-hours 460 \
  --english-curvature --english-codec wiener --english-step 172 --english-si-step 420 \
  --mandarin-codec wiener --mandarin-step 280 --mandarin-si-step 565
.venv/bin/python -I "$D/common.pyz" prepare "$D/common" --lang en
.venv/bin/python -m experiments.asr.kaldi_tiny_calibration_fit \
  "$D/common/kaldi" "$D/short" "$D/tiny-search" --jobs 2
```

预期输出为 `(0.841, 0.243, 0.119, 1.47, -0.096, 0.311, 0.159, 0.205)`。使用 `--english-arc-fit` 构建时，[解码器](kaldi_tiny.py)按包内标志使用这些系数。绑定摘要会随标志一起改变，避免混用不同版本的词类和邻词表。
