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
