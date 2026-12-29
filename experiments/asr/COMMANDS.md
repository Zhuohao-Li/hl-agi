# 从空记忆开始听数字和短词

每段 WAV 只读一个词。先指定语言，再从十个候选中选一个。英文是数字 0 到 9，普通话是「一些、公司、列表、发展、可能、大学、奥地利、学院、政府、日本」。词表外的声音也可能被猜成其中一项。这里测的是十选一正确率，无法据此推断连续语音的转写效果。

## 用自己的录音

在仓库根目录运行。录音用整数 PCM WAV，最长 6 秒。第一条识别命令先打印预测，再按你提供的「大学」纠正。第二条只识别。中英文各用一个记忆文件。

```sh
uv sync --locked --inexact
source .venv/bin/activate
python -m experiments.asr.commands --lang zh daxue.wav --memory zh.bin --correct 大学
python -m experiments.asr.commands --lang zh next.wav --memory zh.bin
python -m experiments.asr.commands --lang en seven.wav --memory en.bin --correct 7
```

- `rules` 靠手写发音和声学规则，把录音逐帧对齐到候选读音，普通话还比较声调。无需录音样本、预训练模型或外部词典。
- `templates` 用动态时间规整匹配之前保存的发音。空记忆显示 `-`，计作答错。模板猜错或前两名接近时，才把反馈写成标签和压缩特征。
- `combined` 冷启动时用规则，之后合并模板距离与规则得分，尚无模板的词仍能当选。融合方式在开发集上比较后固定。

## 公开录音回放

两种语言分别从空记忆开始，每条都先预测、再揭晓正确标签。模板与组合共用同一份反馈。首见指该词在这次回放中首次出现，此时可能已听过其他词。后续也可能换了说话人。

| 测试集 | 方法 | 首见 | 后续 | 全部 |
|---|---|---:|---:|---:|
| 英文数字 | 规则 | 3/10 | 162/290 | 165/300（55.0%） |
| | 模板 | 0/10 | 254/290 | 254/300（84.7%） |
| | 组合 | 6/10 | 256/290 | **262/300（87.3%）** |
| 普通话 | 规则 | 3/10 | 51/90 | 54/100（54%） |
| | 模板 | 0/10 | 65/90 | 65/100（65%） |
| | 组合 | 3/10 | 66/90 | **69/100（69%）** |

记忆上限为每种语言 8,192 字节。英文写入 67 次，峰值 5,606 字节，中文写入 62 次，峰值 6,440 字节。纯规则不写入记忆。[命令行](commands.py)及其导入的仓库源码共 13 个 Python 文件、63,258 字节，另需 Python 3.12 和 NumPy。大小不含运行环境、录音、打分脚本和运行内存。

## 复现

[FSDD](fsdd.py) 取 6 名说话人各数字的第 0–4 号录音。[MSWC](mswc.py) 取中文 test 子集，每个词 10 名说话人，100 条录音的说话人互不重复。各语言独立用种子 2026 打乱。[逐条结果](commands-test.csv)按这个顺序记录，`memory_bytes` 为本条反馈后的文件大小。

```sh
python -m experiments.asr.fsdd
python -m experiments.asr.mswc
python -m experiments.asr.score_commands --split test | diff -u experiments/asr/commands-test.csv -
```

前两条下载并校验公开录音。MSWC 解码需支持 Ogg Opus 的 `afconvert` 或 `ffmpeg`，不同解码器的舍入可能影响结果。最后一条打印汇总并比较 CSV，完全一致时没有差异输出。
