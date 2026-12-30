# 四元语言模型能纠正多少识别错误

固定声学模型和候选格，只替换语言概率。英文用 [OpenSLR 11](https://www.openslr.org/11/) 的四元表，按图中的词 ID 过滤。普通话用训练转写和 [WMT 2011–2013 中文新闻](SCALING.md#跨说话人复核)估计插值式 modified Kneser–Ney 字串概率。原有三元表的打分先扣除一次，接着加入四元表的打分。两种语言都在重新打分后的整张格上做最小贝叶斯风险解码。

## 逐句对照

以下是 [confirm](kaldi_confirm.py) 上的结果，两种语言各 40 人、120 句。每句独立识别。声学参数只用原先的 13.55 小时英文和 13.30 小时普通话，但两种语言都重新估计了三音素决策树、线性变换和高斯混合。这批录音用于选择后续方案，不能当成最后的盲测。

| 同一声学模型 | 三元 | 四元 | 减少的错误 |
| --- | ---: | ---: | ---: |
| [英文](kaldi-tree-en-confirm.csv)，只用主路 | 490 / 2,564 · 19.11% | 404 / 2,564 · 15.76% | 86 词 |
| 英文，融合两路 VoxForge | 446 / 2,564 · 17.39% | 376 / 2,564 · 14.66% | 70 词 |
| [普通话](kaldi-tree-zh-confirm.csv)，按说话人变换选路 | 318 / 1,735 · 18.33% | 282 / 1,735 · 16.25% | 36 字 |

* 英文固定主路语言权重 18，辅助路各为 9，合并比例 2∶1∶1。该表使用原词汇图，未加一万词。融合版 27 人改善、8 人持平、5 人退步。
* 普通话固定权重 18、温度 1.5。声学变换为单位矩阵时回到第一遍候选。24 人改善、9 人持平、7 人退步。用每位说话人的全部录音一起重抽样一万次，CER 降幅的 95% 百分位区间为 0.75 至 3.47 个百分点，英文融合版 WER 为 1.65 至 3.84 个百分点。区间描述这批样本的波动，未校正多次试验。
* 降低适配需要的有效帧数从 500 至 400 在 36 句小验证集上结果不一。13 小时沿用旧树、44 小时沿用旧树、13 小时重建树的错字分别由 67、81、78 变为 59、65、82。在前两个模型的 120 句确认集上，310、302 变为 314、301。正式听写保留 500。
* 四元代价主要是统计表。按 [kaldi_budget](kaldi_budget.py) 的部署文件口径，英文融合版为 1,635.52 MiB，普通话为 512.19 MiB。这里不计 Python、Kaldi、训练语料和实验缓存。较小的[三元表版本](SCALING.md)仍可复现。

## 复跑

先完成 [scale 扩容和确认集准备](SCALING.md)，包括普通话新闻语料和英文 VoxForge 的两路候选。以下命令在仓库根目录执行。新树和旧解码图有不同的状态编号，必须重新建图。英文四元表需要先下载约 1.36 GB 压缩数据，构建还要预留数 GB 磁盘和充足内存。

```sh
.venv/bin/python -m experiments.asr.kaldi_full_download
.venv/bin/python -m experiments.asr.kaldi_full --fourgram
.venv/bin/python -m experiments.asr.kaldi_charlm .cache/kaldi/scale/zh
for lang in en zh; do
  .venv/bin/python -m experiments.asr.kaldi_tree "$lang" all --nj 4 --graphs direct
  if [ "$lang" = zh ]; then
    .venv/bin/python -m experiments.asr.kaldi_scale_decode zh tree dev validation confirm --graphs direct
  else
    .venv/bin/python -m experiments.asr.kaldi_scale_decode en tree dev validation confirm
    for split in dev validation confirm; do
      .venv/bin/python -m experiments.asr.kaldi_full --root .cache/kaldi/tree/en --split "$split"
      .venv/bin/python -m experiments.asr.kaldi_full --root .cache/kaldi/tree/en --split "$split" --fourgram
    done
  fi
  .venv/bin/python -m experiments.asr.kaldi_ablation "$lang" tree confirm > "runs/tree-$lang.csv"
done
.venv/bin/python -m experiments.asr.kaldi_impact en full18_mix fourgram18_mix runs/tree-en.csv
.venv/bin/python -m experiments.asr.kaldi_impact zh gate fourgram runs/tree-zh.csv
.venv/bin/python -m experiments.asr.kaldi_mandarin tree validation > runs/tree-threshold.csv
.venv/bin/python -m experiments.asr.kaldi_listen en .cache/asr/holdout/en-0006.wav --system tree --lm fourgram
.venv/bin/python -m experiments.asr.kaldi_listen zh .cache/asr/holdout/zh-0017.wav --system tree --lm charlm
```

给同一说话人的短会话加上 `kaldi_causal --fourgram` 时，仅重排最终一遍的候选格。该接口独立测试历史录音对适配的影响，英文不合并 VoxForge，普通话不按单位变换回退。它不会保存用户的录音。
