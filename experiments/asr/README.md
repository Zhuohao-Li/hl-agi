# 离线语音识别

**普通话与英语连续听写**使用训练集估计高斯参数、声调与词频，全程不用神经网络。最新 200 句独立抽样上，普通话字错率从 57.48% 降到 50.95%，英文词错率从 61.19% 降到 57.45%。[完整实验](DICTATION.md)含纠错回放和误差区间。[便携版](POCKET.md)的压缩程序为 6,890 字节，语音包另计。上一轮的模型与训练步骤见[基线实验](SPEECH.md)。

[直接复用传统语言模型](CLASSIC.md)后，英语两批累计 WER 从 57.93% 降到 52.55%。这里同时比较了两种词表压缩比例、合并高斯分量与单句特征适配的效果。

**短词和固定口令**可以试试[从空记忆开始的十选一识别](COMMANDS.md)，或按以下步骤录制自己的短语。这里的分类正确率与连续语音的字词错误率分开评测。

## 从两条录音开始

**教程序分辨 three 和 seven，需要存多少东西？** 用同一人读的英文数字各教一次，再放一段他读 seven 的新录音，程序选中了 `7`。单文件程序 8,110 字节，两条发音模板连同标签和文件头 423 字节，合计 **8,533 字节**。这个例子只验证两选一的流程，下面另用三组录音测准确率。

短词实验把一次发音当作一个整体，用声学特征匹配已保存的发音，无需神经网络。可以教单词、数字或固定短语，纠正后下一次匹配就能用到新发音。程序只在已有词条里选最相似的一项，没见过的词也可能被误认。连续语音需要另外解决切分和解码。

## 用自己的声音试一次

从仓库根目录启动本机网页。使用 Python 3.12，首次安装依赖后，无需下载语料或连接模型服务。

```sh
uv sync --locked --inexact
.venv/bin/python -m experiments.asr.serve
```

打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。点「录音」说“开灯”，停止后试听，填入“开灯”并保存。再教一次“关灯”，然后重新说其中一个词。页面展示最多三个候选，距离越小越接近，距离值不代表概率。猜错时用当前录音填入正确文本并保存即可。

- 一次最多 6 秒，也可以选本地音频。浏览器混成单声道并重采样到 8 kHz，录音只发到本机。点击录音才申请麦克风权限，停止后释放。
- 默认词典在 `.cache/asr/voice.bin`。文件保存标签、口音和压缩声学特征，不保存原始波形。用 `--book .cache/asr/mine.bin --port 8766` 可以换词典和端口。按 Ctrl+C 停止服务。
- 方言栏留空时匹配全部发音。填写 `en` 时匹配 `en` 及 `en-` 开头的标签。若要限定口音，在录音前填好这一栏。这个提示由使用者给出。
- 每组「词条、口音」最多留 10 条模板，超出时替换最旧的一条。再次保存相同的量化特征会改写原标签。换一段发音再保存则增加样本。

## 只用 Python 标准库

[单文件程序](tiny.py) 与网页共用 `HLV1` 词典格式。下面第一条命令下载并校验英文数字录音。后续命令用 `-I -S` 禁用用户环境和第三方包，只运行单文件程序。自己的 WAV 需为单声道、8 kHz、16 位整数 PCM，保留至少 45 毫秒有效声音。

```sh
.venv/bin/python -m experiments.asr.fsdd
book=.cache/asr/two.bin
.venv/bin/python -I -S experiments/asr/tiny.py "$book" .cache/asr/fsdd/7_george_5.wav --teach 7 --tag en
.venv/bin/python -I -S experiments/asr/tiny.py "$book" .cache/asr/fsdd/3_george_5.wav --teach 3 --tag en
.venv/bin/python -I -S experiments/asr/tiny.py "$book" .cache/asr/fsdd/7_george_0.wav --tag en
wc -c experiments/asr/tiny.py "$book"
```

从空词典开始，上面两次保存后的文件分别为 259 和 423 字节。去掉首尾静音后，每 15 毫秒取一个 30 毫秒窗口，计算 10 个梅尔频率倒谱系数（MFCC）、能量、能量变化和相对音高。每个值压到 4 位，一段含 `n` 帧的发音占 `ceil(13 × n / 2)` 字节，另加 5 字节记录头、UTF-8 词条与口音。整个词典共用 4 字节文件头。

三组语料合起来有 20 个不同词条、290 条发音，导出的词典为 **53,122 字节**，加上单文件程序共 **61,232 字节**。体积统计不含 Python 解释器、标准库、录音和运行内存。网页及批量评测另用 NumPy 版实现，不计入单文件体积。

## 准备三组录音并复测

首次准备时联网下载，校验后放在 `.cache/asr/`。普通话和粤语的 Opus 音频需要 macOS 的 `afconvert` 或 FFmpeg。不同解码器可能在舍入时产生差异。评测只读本地缓存，不会修改个人词典。

```sh
.venv/bin/python -m experiments.asr.fsdd
.venv/bin/python -m experiments.asr.mswc
.venv/bin/python -m experiments.asr.cantonese
mkdir -p runs
.venv/bin/python -m experiments.asr.benchmark > runs/asr.csv
diff -u experiments/asr/results.csv runs/asr.csv
```

要试用完整词典，给 `benchmark` 加上 `--export .cache/asr/demo.bin`，再运行 `.venv/bin/python -m experiments.asr.serve --book .cache/asr/demo.bin`。导出需要一个尚不存在的文件名，后续在网页上保存会更新所选词典。

| 语料 | 教给程序的录音 | 如何留出评测样本 |
| --- | --- | --- |
| [MLCommons MSWC 中文子集](https://mlcommons.org/datasets/multilingual-spoken-words/) · CC BY 4.0 | 从训练集选出现最多的 10 个词，如“大学”“学院”“政府”。每词 10 条 | 每词开发 5 条、测试 10 条。共 250 条录音，每位说话人只出现一次 |
| [Jakobovski 等人的 FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) · CC BY-SA 4.0 | 6 人各读 10 个英文数字，每人每个数字选编号 5–7 的 3 条录音 | 编号 45–49 用于开发，0–4 用于测试。两组各 300 条，测试时说话人已见过，匹配时不提供身份 |
| 粤语数字 | [粵音資料集叢 kt](https://github.com/jyutnet/jyutnet-cantonese-syllables) 每个数字一个音节，CC BY 4.0 | 另一位说话人 [Cameron Wong](https://huggingface.co/datasets/real-ssb22/cameron-voice) 的 10 条人声音节，GPL-3.0-or-later |

## 语速和口音怎样影响结果

[评测脚本](benchmark.py)先在开发集比较三种方法。把两段录音均匀拉伸到同一长度，普通话答对 33/50，英文答对 274/300。换成动态时间规整（DTW），允许同一个词的前半段说得快、后半段拖长，分别升至 38/50 和 285/300。再把特征压到 4 位，并减小不同说话人长期音色的影响，分别为 40/50 和 285/300。这一步同时改了两处，无法单独归因于量化。

[测试集结果](results.csv)按每段录音的第一候选计分。三种设置使用相同的测试录音，最后一行给出正确的语言或方言提示。

| 词典和匹配范围 | 词典字节 | 普通话词语 | 英文数字 | 粤语数字 |
| --- | ---: | ---: | ---: | ---: |
| 中英混合，不指定语言 | 50,182 | 56/100 | 286/300 | 2/10 |
| 加入 10 条粤语发音，不指定语言 | 53,122 | 51/100 | 286/300 | 4/10 |
| 同一份三语词典，指定 `zh`、`en` 或 `yue` | 53,122 | 77/100 | 286/300 | 6/10 |

英语和粤语都用 `0` 到 `9` 作为输出，加入粤语前也有机会猜对数字。新发音让粤语多答对两条，同时让普通话少答对五条。限定语言后，普通话和英文分别回到了单独词典的成绩，普通话词典 19,266 字节、准确率 77%，英文词典 30,920 字节、准确率 95.33%。粤语测试只有一位说话人的十个音节，每多答对一条就改变十个百分点，不能据此推断日常粤语的听写能力。
