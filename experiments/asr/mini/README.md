# A 570-line English and Mandarin speech decoder

One WAV in, one transcript out. This offline decoder uses GMM-HMMs, a finite-state search graph and rules for choosing between competing transcripts. It runs directly on the prepared models and native Kaldi/OpenFst tools from the [9.36 MB bilingual package](../compact-scores/9.36MB/). Inference needs no neural network or network connection.

[**Play the 30-second demo**](https://raw.githubusercontent.com/Zhuohao-Li/hl-agi/main/demos/asr/mini/HL-ASR-570.mp4) · [Captions, clip IDs and audio credits](../../../demos/asr/mini/) · [Full evaluation](#full-evaluation-from-raw-wavs)

[![Offline speech recognition without neural networks. English scored 10.15% WER on LibriSpeech test-clean and Mandarin scored 12.61% CER on AISHELL-1 test. The 570-line Python decoder includes embedded Bash and runs on Kaldi and OpenFst. The 9.36 MB setup creates an 888.5 MB cache.](../../../demos/asr/mini/HL-ASR-570.png)](https://raw.githubusercontent.com/Zhuohao-Li/hl-agi/main/demos/asr/mini/HL-ASR-570.mp4)

## Full evaluation from raw WAVs

The 570-line decoder processed **9,796 WAVs (15.43 hours)**. Each file ran in a separate Python process with a new temporary directory. Only the prepared models and native tools persisted. Every file went through feature extraction, acoustic search, speaker adaptation and final decoding again. The run reused zero precomputed acoustic features, speaker transforms, lattices or transcripts.

| Full split | WAVs | Edits / reference units | Corpus error | Exact transcripts |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean | 2,620 | 5,335 / 52,576 words | **10.15% WER** | 815 |
| AISHELL-1 test | 7,176 | 13,211 / 104,765 characters | **12.61% CER** | 2,713 |

The [runner](../mini_wav.py) sealed both prediction sets before the [scorer](../mini_wav_score.py) read the references. The scorer verified the audio hashes and corpus manifests. The error rate is the total number of substitutions, insertions and deletions divided by the number of reference words or characters. The decoder sees the whole current utterance, so the timed captions in the demo illustrate offline results.

[Machine-readable results](../compact-scores/9.36MB/fresh-wav/results.json) · [Speaker counts](../compact-scores/9.36MB/fresh-wav/speakers.csv) · [Error histograms](../compact-scores/9.36MB/fresh-wav/histogram.csv)

Earlier experiments used 390 recordings per test split. Excluding these IDs gives the following sensitivity check. Speakers can still overlap with the earlier recordings.

| Remaining subset | WAVs | Edits / reference units | Corpus error | Exact transcripts |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean | 2,230 | 4,480 / 44,501 words | **10.07% WER** | 690 |
| AISHELL-1 test | 6,786 | 12,495 / 99,050 characters | **12.61% CER** | 2,557 |

## What the 570 lines cover

| Source | Physical lines | Work performed |
| --- | ---: | --- |
| [search.py](search.py) | 124 | Validate the WAV, extract features and Mandarin pitch, search the graph and adapt to the current speaker |
| [english.py](english.py) | 301 | Adjust word costs using pronunciation, suffixes and word classes, then use more distant words to resolve close calls |
| [\_\_main\_\_.py](__main__.py) | 145 | Choose the acoustic pass, replace the first language model, minimize expected edit errors and print the transcript |

The count includes all Python and embedded Bash, comments, imports and blank lines. Run `wc -l experiments/asr/mini/*.py` from the repository root. The three files total **21,956 bytes** or **8,795 bytes** in the tested compressed Python zipapp.

Model training, model preparation, native engines, NumPy and evaluation are separate. Preparing the 9,362,913-byte release creates a **888.5 MB** bilingual cache on the test machine. The mini decoder reads that cache without importing the original project or invoking its Python decoder or Kaldi recipe scripts. Its scope is one complete utterance at a time, with the language supplied by the caller.

## How the rules work

* If a short clip leaves the speaker transform unchanged, use the first search pass. Otherwise use the speaker-adapted candidates. Mandarin gets an extra adaptation step.
* When English word history is sparse, lean more on word classes. A four-gram already covers three previous words, so the [candidate selection rule](english.py#L215-L239) considers context 4 to 12 words away and counts repeated evidence only once.
* Both languages replace the search grammar with a more precise language model. The final pass uses word posteriors to minimize expected edits. Mandarin outputs characters and English separates words with spaces.

## Run it

The three source files require Python 3.12, NumPy and a trusted, prepared bilingual cache. The measured build targets Apple silicon and macOS 26+. The executable and trained assets are local build products, excluded from this repository. Point `PACKAGE` at the [exact release](../compact-scores/9.36MB/#verify-the-numbers) and `CACHE` at the intended cache directory. Skip the prepare command if it already exists.

```sh
.venv/bin/python -I "$PACKAGE" prepare "$CACHE"
.venv/bin/python -I "$PACKAGE" verify "$CACHE"
.venv/bin/python -I experiments/asr/mini "$CACHE" en english.wav
.venv/bin/python -I experiments/asr/mini "$CACHE" zh mandarin.wav
```

Use mono 16 kHz PCM16 WAV files. To create the same standalone code archive without copying tests, documents or bytecode, choose a new output path.

```sh
.venv/bin/python -c 'from experiments.asr.mini_verify import package
from pathlib import Path
print(package(Path("asr-mini.pyz")))'
.venv/bin/python -I asr-mini.pyz "$CACHE" en english.wav
```

### Repeat the raw-WAV test

Prepare both pinned test sets as described in [the official export guide](../OFFICIAL.md). The WAVs belong in `.cache/asr/kaldi_official/en` and `.cache/asr/kaldi_official/zh`. Use the compressed mini archive created above and a new directory for each run. The runner verifies the release, model cache and source bytes before launching any workers.

```sh
set -eu
mkdir -p runs
OUT=runs/mini-raw
.venv/bin/python -m experiments.asr.mini_wav asr-mini.pyz "$PACKAGE" "$CACHE" \
  .cache/asr/kaldi_official "$OUT" --jobs 11
.venv/bin/python -m experiments.asr.mini_wav_score "$OUT" "$OUT/report"
```

The order of completion and per-clip timings vary across runs. Compare the per-language token map digests and aggregate counts in `report/results.json`. Keep the per-clip JSONL private.

<details>
<summary>Earlier candidate replay and spot checks</summary>

An earlier [comparison](../mini_verify.py) reused saved candidates for 9,796 recordings and started from audio for just 64 WAVs per language. Those [English](../compact-scores/9.36MB/mini-en.json) and [Mandarin](../compact-scores/9.36MB/mini-zh.json) checks remain available separately. The full raw-WAV results above have two additional English edits (5,335 vs. 5,333) and one additional Mandarin edit (13,211 vs. 13,210). The two runs did not produce identical transcripts.

</details>
