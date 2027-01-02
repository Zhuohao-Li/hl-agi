# Three recordings from the full WAV test

[Watch the 30-second clip](HL-ASR-570.mp4) · [Captions](HL-ASR-570.srt) · [Decoder and results](https://github.com/Zhuohao-Li/hl-agi/tree/main/experiments/asr/mini)

The animated subtitles follow the recorded speech during playback. The decoder uses a complete WAV before returning a transcript. The English gloss of the Mandarin question is a translation added to the video.

| Split | Recording ID | Search candidate | Final output | Reference |
| --- | --- | --- | --- | --- |
| LibriSpeech test-clean | `6930-81414-0010` | a flash of light | a flash of light | a flash of light |
| AISHELL-1 test | `BAC009S0764W0229` | 舞厅 | 五天 | 五天 |
| LibriSpeech test-clean | `260-123440-0003` | waiting | wedding | waiting |

The table shows selected words. For each WAV the [comparison script](https://github.com/Zhuohao-Li/hl-agi/blob/main/demos/asr/mini_example.py) extracts one best path from a fresh acoustic search at an acoustic scale of 1/15. It then runs the normal final decoder over that same set of alternatives. The final stage includes language-model replacement, minimum-risk decoding and, for adapted English, extra rescoring. A difference between the outputs cannot be attributed to any one rule. Examples were chosen to illustrate a match, a fix and a regression. All clips contribute to the reported rates.

## Reproduce the examples

Use the [prepared 9.36 MB build](https://github.com/Zhuohao-Li/hl-agi/tree/main/experiments/asr/mini) and the repository’s pinned WAV export. Run from the repository root.

```sh
.venv/bin/python -m demos.asr.mini_example "$CACHE" en .cache/asr/kaldi_official/en/0060.wav
.venv/bin/python -m demos.asr.mini_example "$CACHE" zh .cache/asr/kaldi_official/zh/0107.wav
.venv/bin/python -m demos.asr.mini_example "$CACHE" en .cache/asr/kaldi_official/en/0182.wav
```

## Audio and text credits

* [LibriSpeech](https://www.openslr.org/12/) © 2014 Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The two English recordings and reference text are from test-clean.
* [AISHELL-1](https://www.openslr.org/33/) by Beijing Shell Shell Technology Co., Ltd., [Apache License 2.0](Apache-2.0.txt). Hui Bu, Jiayu Du, Xingyu Na, Bengu Wu and Hao Zheng, *AISHELL-1: An Open-Source Mandarin Speech Corpus and A Speech Recognition Baseline*, Oriental COCOSDA, 2017.

The video uses real speech from the test sets. Playback copies were level-adjusted, resampled and encoded as AAC. Short phrases are repeated. Captions and an English translation were added. The plots are derived from these WAVs. These presentation edits were made after recognition. The recognizer received the original 16 kHz mono WAVs.
