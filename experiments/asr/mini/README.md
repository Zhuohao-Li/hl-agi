# A 570-line English and Mandarin speech decoder

One WAV in, one transcript out. This offline decoder uses GMM-HMMs, a finite-state search graph and rules for choosing between competing transcripts. It runs directly on the prepared models and native Kaldi/OpenFst tools from the [9.36 MB bilingual package](../compact-scores/9.36MB/). Inference needs no neural network or network connection.

![Line counts and checks against the original bilingual decoder](../compact-scores/9.36MB/mini.png)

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
* When English word history is sparse, lean more on word classes. A four-gram already covers three previous words, so the later topic rule considers context 4 to 12 words away and counts repeated evidence only once.
* Both languages replace the search grammar with a more precise language model. The final pass uses word posteriors to minimize expected edits. Mandarin outputs characters and English separates words with spaces.

## Comparison with the original decoder

| Test set | Matching transcripts from saved lattices | Matching fresh WAV decodes | Errors on the full lattice replay |
| --- | ---: | ---: | ---: |
| [LibriSpeech test-clean](../compact-scores/9.36MB/mini-en.json) | 2,620 / 2,620 | 64 / 64 | 5,333 / 52,576 words · **10.14% WER** |
| [AISHELL-1 test](../compact-scores/9.36MB/mini-zh.json) | 7,176 / 7,176 | 64 / 64 | 13,210 / 104,765 characters · **12.61% CER** |

The full comparison reruns the mini language scoring and decoding on the original acoustic candidates. We compared every output token with the frozen decoder before scoring. Separately, the mini zipapp processed 64 WAVs per language from scratch, evenly spaced by recording ID including both endpoints. This checks the new acoustic search on a sample. The full error rates come from the lattice replay.

Earlier experiments used 390 clips from each test set. See the [original results and exclusions](../compact-scores/9.36MB/#full-test-results) for the evaluation history. No test audio, reference text or transcripts are included here.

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

### Verify the comparison

The [audit program](../mini_verify.py) uses the original [per-WAV evaluation work directories](../compact-scores/9.36MB/#verify-the-numbers), prepared test exports and local WAVs. It verifies model and lattice provenance and checks the full token map against a digest computed from the original decoder. Archive the JSON reports outside the source directory.

```sh
for lang in en zh
do
  .venv/bin/python -m experiments.asr.mini_verify "$lang" "$CACHE" "$OUT/search-$lang" \
    --jobs 3 --clips 64 > "$OUT/mini-$lang.json"
done
```

The default comparison uses 64 fresh WAVs per split. Set `--clips` to 2620 for English or 7176 for Mandarin for an exhaustive second check from audio.
