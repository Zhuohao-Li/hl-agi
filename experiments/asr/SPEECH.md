# 普通话和英文连续语音实验

从一段 WAV 到整句转录，[listen.py](listen.py) 只使用 Python 标准库和 NumPy。训练与推理均不用神经网络。声学特征提取、似然计算、词典构建和搜索都用手写算法实现，训练语音决定每个音素的统计参数，训练转录决定哪些词更常见。这些数据和代码分开计量。

## 能识别到什么程度

在预先固定的 [200 条录音](holdout.csv)上，每个版本从同一段波形开始，独立解码。普通话按字，英文按词，数字为替换、删除、插入的总数除以参考长度，越低越好。未删除生词、静音输出或识别失败的句子。以下四版的参数在这次测试中均保持不变。

| 方法 | AISHELL-1 普通话 CER，100 句 | LibriSpeech test-clean 英语 WER，100 句 |
| --- | ---: | ---: |
| 单高斯基线 | 1,287 / 1,438 · 89.50% | 2,007 / 2,161 · 92.87% |
| 第一轮四分量 | 1,093 / 1,438 · 76.01% | 1,746 / 2,161 · 80.80% |
| 轻量版 small | 873 / 1,438 · 60.71% | 1,517 / 2,161 · 70.20% |
| 扩展版 wide | **780 / 1,438 · 54.24%** | **1,319 / 2,161 · 61.04%** |
| [Hy ASR 3.0 表 1](https://arxiv.org/html/2611.14908v1#S4.T1) 报告值 | 1.37% | 1.19% |

**距离通用听写还有很大差距。** 扩展版与报告值相差 52.87 和 59.85 个百分点。报告给出公开测试集分数，我们只抽样，每套系统的文本规范化也可能不同。这里没有运行 Hy ASR，也没有在这 200 句上做两系统的直接对照。

扩展版相对轻量版，普通话 53 句少错、29 句持平、18 句多错。英文 69 句少错、17 句持平、14 句多错。即使声学判断理想，扩展版仍有 77 个参考字和 120 个参考词完全不在可输出集合中。输出集合包含短语内的字词，某个字可以在短语中出现却无法单独输出。

## 在本机听一句

从仓库根目录运行。已有本机缓存可直接使用。新环境请先按后面的步骤生成语音包。语音包只含统计参数和解码词典。脚本一次读取一段单声道 PCM16 WAV，采样率 8 或 16 kHz，需要手动选择语言。

```sh
.venv/bin/python experiments/asr/listen.py .cache/asr/zh-wide.hlc .cache/asr/sentences/zh-0000.wav
.venv/bin/python experiments/asr/listen.py .cache/asr/en-wide.hlc .cache/asr/sentences/en-0000.wav
```

首测第 0 条普通话中，“甚至出现交易几乎停滞的情况”被识别为“甚至出现交易九股权之的情况”。前后词组正确，中间连续四字仍然判错。英文同样会把一个词切成几个短词。

| 本地文件 | 轻量版字节 | 扩展版字节 |
| --- | ---: | ---: |
| 共享推理脚本 | 7,382 | 7,382 |
| 普通话包 | 56,727 | 217,530 |
| 英文包 | 76,813 | 252,409 |
| 两种语言合计 | **140,922** | **477,321** |

复制一个脚本和需要的 `.hlc` 文件即可做冻结推理。统计不含 Python、NumPy、运行内存、训练代码和可选个性化模块。每包已经包含量化声学参数、词频代价、发音和必要的上下文数据。Git 只发布代码与计分表，语音包、录音、外部词典和个人资料保留在本机。体积为本次实测，重新拟合的压缩大小可能因浮点运算略有不同。

## 反馈如何改变代码

1. **断开的发音路径。** 依赖词典完整匹配时，838 条英文训练语音只用上 527 条。[补充拼读规则](g2p.py)用词根和字母组合补齐训练时的读音，838 条都能对齐。猜出的发音只用于估计声学参数。
2. **同一个音素有多种读法。** 每隔 10 ms 取一个 25 ms 窗口，计算 13 维倒谱和能量特征，加上一、二阶差分，共 39 维。每个音素有三个从左到右的状态。先均匀分段，再用[强制对齐](align.cpp)和统计重估交替修正。把一个高斯分量逐步分裂成多个，用 EM 更新每个分量。[四位码表](fourbit.py)分别存均值和对数方差。解码时估计一次全句频率伸缩，逐帧选每个状态代价最低的分量。
3. **中文同音字挤掉其他候选。** 旧版无声调，每个音节只剩最常见的字。在上一轮独立的 721 字中，325 字根本不能输出。新版本从训练转录中挑选 3,000 个两到四字的[常见词组](phrases.py)，以整体读音参与动态规划。开发集单独重估单字频率会把错字从 155 增至 158，加入短语降至 137。把短语扩大到 15,000 个又升至 147，保留 3,000 个。
4. **英语连读。** 先用[高频词和词对](english_words.py)允许相邻词连续发音，再根据前后音素修正[词内边界的声学均值](context.py)。4,000 词开发实验从 376 个词错降至 356 个。扩展版增至 12,000 词和 32 个分量。两种语言的轻量版都用 4 个分量，扩展版都用 32 个分量。
5. **推理搜索。** 所有词条共用状态前缀树，保留静音和连续词两种路径，逐帧累加代价并回溯。批量评测可用[原生内核](fast_decode.cpp)加速。对两种语言各 12 句，纯 NumPy 与原生解码的逐句错误表一致。

小规模开发使用各自最后一位训练说话人的前 12 条，见[开发记录](voice-dev.csv)。单个说话人上的改进有较大不确定性。原始[首测](paired-pilot.csv)和[第一次确认](confirmation.csv)分别使用每种语言 20 和 50 条。新评测从每个公开测试分区划出 100 个等长区间，取各区间四分之一处的行，索引定义见 [holdout.py](holdout.py)。三批录音行号和音频互斥。

共核对 4,262 条训练与开发录音、340 条测试录音，跨分区没有完全相同的解码 PCM。扩充的训练文本里出现过两句普通话测试句，表中保留并标成 `seen_text=1`。剔除这两句后扩展版为 774 / 1,417（54.62%）。英文没有整句重合。普通话按单个汉字、字母或数字计分，忽略标点和空格，英文按小写字母及词内撇号分词，细则见 [tokens](speech.py)。

## 从公开语料复现

使用 Python 3.12、C++17 编译器、curl、macOS 的 afconvert 或 FFmpeg。PyArrow 只在首次准备 Parquet 数据时使用。下载、校验和训练产生的文件均在 `.cache/asr/`。初次下载可能受公开镜像限速影响。

```sh
uv sync --locked --inexact
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m experiments.asr.pronounce
.venv/bin/python -m experiments.asr.libri_train
uv run --no-project --python 3.12 --with pyarrow==27.0.0 python -m experiments.asr.aishell_train
uv run --no-project --python 3.12 --with pyarrow==27.0.0 python -m experiments.asr.mandarin_text
uv run --no-project --python 3.12 --with pyarrow==19.0.1 python -m experiments.asr.english_text
.venv/bin/python -m experiments.asr.fit_speech en --supplement
for lang in zh en
do
  .venv/bin/python -m experiments.asr.fit_speech "$lang"
  .venv/bin/python -m experiments.asr.fit_mixture "$lang"
  .venv/bin/python -m experiments.asr.export_voice "$lang" --components 4
  .venv/bin/python -m experiments.asr.export_voice "$lang" --components 8
  .venv/bin/python -m experiments.asr.build_voice "$lang"
  .venv/bin/python -m experiments.asr.fit_mixture "$lang" --extend
  .venv/bin/python -m experiments.asr.build_voice "$lang" --profile wide
done
```

[普通话声学训练](aishell_train.py)从 [AISHELL-1](https://www.openslr.org/33/) 35 个训练分片取固定子集，排除 S0723 后实际拟合 3,309 句，约 4.06 小时。[英文声学训练](libri_train.py)用 [LibriSpeech train-clean-5](https://www.openslr.org/31/) 的固定 200 MiB 前缀，排除 460 后实际拟合 838 句，约 3.00 小时。语言统计另从 AISHELL-1 和 [LibriSpeech train-clean-100](https://www.openslr.org/12/) 的训练分区只读转录，排除相同的开发说话人，分别使用 119,738 和 28,413 句。训练发音来自 [CMUdict](https://github.com/cmusphinx/cmudict) 和 [pinyin-data](https://github.com/mozillazg/pinyin-data)。源版本、许可和校验值见各下载脚本。

```sh
mkdir -p runs
.venv/bin/python -m experiments.asr.sentences
.venv/bin/python -m experiments.asr.confirmation
.venv/bin/python -m experiments.asr.holdout
.venv/bin/python -m experiments.asr.audit_speech
.venv/bin/python -m experiments.asr.score_voice > runs/voice-dev.csv
.venv/bin/python -m experiments.asr.score_voice --split holdout > runs/holdout.csv
diff -u experiments/asr/holdout.csv runs/holdout.csv
.venv/bin/python -m pytest -q experiments/asr
```

`score_voice` 加 `--numpy` 可切换到单文件解码实现。开发和测试的逐句表包含参考字词数、四版的编辑次数、词表外字词数和整句重合标记。旧表可用 `python -m experiments.asr.compare_speech --split pilot` 和 `--split confirmation` 复跑。

## 说完一句再纠正

[personal.py](personal.py) 是可选的增量学习命令。它先打印当前识别结果，再按照 `--correct` 参数给出的真实文本更新。每位说话人和每种语音包应各用一个文件名。以下示例使用首测中的一条公开录音，第二条命令仅识别另一段音频。

```sh
.venv/bin/python -m experiments.asr.personal .cache/asr/zh-small.hlc .cache/asr/example-speaker.bin .cache/asr/sentences/zh-0000.wav --correct "甚至出现交易几乎停滞的情况"
.venv/bin/python -m experiments.asr.personal .cache/asr/zh-small.hlc .cache/asr/example-speaker.bin .cache/asr/sentences/zh-0358.wav
```

纠错时先用发音词典把文本对齐到音频。对有把握的部分，按音素状态累计实测特征与声学预测的差值。相同状态的高斯分量和相邻发音共用一份偏移。普通话每状态保存 39 个有符号字节，英文只保存前 13 个静态系数，再加计数和语音包校验值。文件中没有波形或文字，仍应作为个人数据保管。缺少发音的词会跳过，不会凭一条纠正自动学会新词。要登记任意短语请使用[声音词典](README.md)。

**在线更新有时会退步，默认关闭。** 在两位开发说话人的[各 12 句回放](profile-dev.csv)中，普通话错误 137 → 137，英语 356 → 347。接着在同一批 200 句上做额外的[按说话人回放](profile-test.csv)。每人都从空文件开始，当前句计分以后才给出纠正文本，只有之后的句子能用到它。这项实验模拟人工纠错，单独报告。

| 轻量版 | 说话人 | 固定参数 | 逐句纠正 | 最大个人文件 |
| --- | ---: | ---: | ---: | ---: |
| 普通话 CER | 20 | 873 / 1,438（60.71%） | 898 / 1,438（62.45%） | 4,334 B |
| 英文 WER | 40 | 1,517 / 2,161（70.20%） | 1,519 / 2,161（70.29%） | 1,301 B |

其中两句英文完全无法对齐，计分后跳过更新。匿名说话人编号只用来隔离历史。普通话来自[原始音频路径](speakers.py)，英文来自公开样本编号。重跑时临时创建独立的个人文件，不读写自己的配置。

```sh
.venv/bin/python -m experiments.asr.score_personal --split holdout > runs/profile-test.csv
diff -u experiments/asr/profile-test.csv runs/profile-test.csv
```
