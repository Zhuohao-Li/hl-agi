# 36 fewer word errors. 3 fewer perfect transcripts.

[**Download the 21-second listening test** · MP4, 1.33 MB](https://raw.githubusercontent.com/Zhuohao-Li/hl-agi/main/demos/asr/listen.mp4) &nbsp; · &nbsp; [**Try the interactive replay** · ZIP, 100 KiB](https://raw.githubusercontent.com/Zhuohao-Li/hl-agi/main/demos/asr/replay.zip)

Unzip and open `replay.html` in a browser. Listen to two clips from the same reader and chapter, pick the missing words, then move the cutoff. Everything runs offline. The page replays saved decisions and scores all 1,025 clips. It cannot transcribe new audio.

## Would a stricter rule catch the mistake?

The reranker corrected **option → auction** and changed **left → laughed** by mistake. The wrong edit scored higher. Set the cutoff to **0.20** and only the mistake survives in these two clips.

![The two proposed edits score 0.103 and 0.665. At 0.00 both pass, at 0.20 only the wrong one passes, and at 0.70 neither passes. WER on 1,025 clips is 7.75%, 7.77% and 7.94% respectively.](cutoff.gif)

The two examples were chosen to show opposite outcomes. The scores measure the advantage of editing over keeping the original candidate. They can exceed 1. The reported cutoff was 0.00. The other settings are exploratory.

## Why did fewer word errors mean fewer perfect transcripts?

The two runs used the same candidate lattices for a **LibriSpeech dev-clean subset** of 1,025 clips, 40 readers and 20,402 reference words. This subset helped select the configuration. It provides development evidence only.

| English reranker | Extra data file | Word errors | Corpus WER | Exact transcripts |
| --- | ---: | ---: | ---: | ---: |
| Context table | 339,128 B | 1,617 | 7.93% | 422 |
| Word and gap scorer | 212 B | 1,581 | 7.75% | 419 |

**19 clips became perfect and 22 lost their perfect match.** Those changes added four word errors in total. The 584 clips with mistakes in both runs contributed 40 fewer word errors. The remaining 400 stayed perfect. Word error rate (WER) counts every insertion, deletion and substitution. A transcript loses its exact match on the first error.

## What fits in 212 bytes?

The [new scorer](../../experiments/asr/kaldi_margin.py) weighs a proposed change against keeping the original word or gap. Handwritten features capture how well the alternative fits nearby words, how uncertain the decoder is and how the change affects the next three words. The scorer evaluates all edits against the same original transcript.

The [parameter file](../../experiments/asr/kaldi_margin_fit.py) contains 26 weights for substitutions, 26 for insertions and deletions, and a four-byte header. The weights were fitted on 1,842 short training clips from 921 readers. Both file sizes exclude code and shared models. This comparison used the 50 MB budget configuration with Kaldi GMM-HMMs, a four-gram language model and no neural inference.

Inspired by Jiayi Weng’s [Heuristic Learning experiments](https://trinkle23897.github.io/beating-neural-nets/). [Experiment notes](../../experiments/asr/ENGLISH-HL.md#压缩后怎样选择重排规则) · [Per-clip counts](../../experiments/asr/english-hl-compact.csv) · [Separate full-test results](../../experiments/asr/compact-scores/)

<details>
<summary><strong>Check every clip with Python 3</strong></summary>

From the repository root, run the following command. No packages or model downloads are needed.

```sh
python3 demos/asr/test_replay.py
```

The check compares every ID, reference length and error count with the published `previous` and `margin` columns. Each clip uses its own token IDs. Zero denotes a gap. The replay stores the original choices and the winning positive alternative for each affected position. Moving a nonnegative cutoff can only accept or reject that winner. The original context table scores stay fixed. Reference tokens enter only when scoring or revealing the answer.

To rebuild from the original [development setup](../../experiments/asr/ENGLISH-HL.md), supply the two restored Kaldi directories, the development directory and the two sealed first-pass searches. This step also needs FFmpeg with libmp3lame.

```sh
.venv/bin/python -m demos.asr.export \
  "$PREVIOUS_KALDI" "$MARGIN_KALDI" "$DEV" "$PROBE_SEARCH" "$SELECT_SEARCH" \
  runs/rebuilt-replay.html
```

[The exporter](export.py) verifies the first-pass files, checks that both runs use identical posterior candidates, replays all decisions against the full scorer and matches every edit count before embedding the two audio previews.

</details>

**Audio and reference text** from [LibriSpeech](https://www.openslr.org/12/) © 2014 Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Recordings `2035-147961-0036` and `2035-147961-0024` were peak-normalized and encoded for playback. Captions add punctuation and capitalization. The comparison uses the original normalized tokens.
