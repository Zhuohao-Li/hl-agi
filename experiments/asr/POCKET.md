# 便携听写与口令

需要 Python 3.12 和 NumPy。推理不用编译器、网络或神经网络。每段 WAV 一次识别，按语言选择程序参数。新环境先按[训练与导出步骤](SPEECH.md#从公开语料复现)准备要用的 `.hlc` 语音包。只识别十个固定口令时可以跳过语音包。

```sh
.venv/bin/python -m experiments.asr.pack_pocket
cd .cache/asr
../../.venv/bin/python -I pocket.pyz zh-wide.hlc holdout/zh-0017.wav
../../.venv/bin/python -I pocket.pyz en-small.hlc holdout/en-0006.wav
../../.venv/bin/python -I commands.pyz --lang en fsdd/7_george_5.wav --memory demo.bin --correct 7
../../.venv/bin/python -I commands.pyz --lang en fsdd/7_george_6.wav --memory demo.bin
```

- **连续听写**只需复制 `pocket.pyz` 和对应的一个语音包。到目标目录运行 `python -I pocket.pyz zh-wide.hlc speech.wav`。语音包已包含高斯参数、词典、词频和英文邻音修正。便携版从[完整版](DICTATION.md)保留声道融合、混合分量平滑、词频调整和英语发音变体，省去声调表、词对重排与个人词汇更新。
- **十选一口令**只需复制 `commands.pyz`，每种语言的在线记忆另占最多 8,192 字节。上例先纠正一个 seven，下一条录音的规则误猜成 0，记忆和组合结果都给出 7。见[400 条完整结果](COMMANDS.md)。

## 大小和识别率

两个程序都是直接打包的压缩 Python 源码，听写程序 6,890 字节，口令程序 29,390 字节。下表计入听写程序和一个包，不含 Python、NumPy、录音和运行内存。每种语言使用前一批 100 句固定样本。下表与[新样本测试](dictation-fresh.csv)的分母不同。

| 程序与参数 | 总字节 | 便携版错误率 | 原 listen.py 同参数错误率 |
| --- | ---: | ---: | ---: |
| 普通话 small | 63,617 | 851 / 1,438（59.18%） | 60.71% |
| 普通话 wide | 224,420 | 775 / 1,438（53.89%） | 54.24% |
| 英语 small | 83,703 | 1,548 / 2,161（71.63%） | 70.20% |
| 英语 wide | 259,299 | 1,302 / 2,161（60.25%） | 61.04% |

两种语言共用一份程序，搭配两个 small 包合计 140,430 字节，两个 wide 包合计 476,829 字节。英语 small 的词错率上升了 1.43 个百分点，需要小包时可继续用[原解码器](listen.py)。

[逐句记录](pocket-test.csv)使用现有 C++ 搜索加速批量评分，程序本身采用相同规则的 NumPy 搜索。从仓库根目录可直接复核。去掉 `--numpy` 可用本地编译的加速内核。

```sh
.venv/bin/python -m experiments.asr.score_pocket --numpy --jobs 4 > runs/pocket.csv
diff -u experiments/asr/pocket-test.csv runs/pocket.csv
```
