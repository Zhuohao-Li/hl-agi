# Offline English and Mandarin ASR in a 9.36 MB package

[Full test counts](#full-test-results) · [What's in the file](size.json) · [How to verify](#verify-the-numbers) · [Decoder source](https://github.com/Zhuohao-Li/hl-agi/tree/f9f6a0bf473c6647f243ee91335dd9e7bb987ec4/experiments/asr)

Inspired by Jiayi Weng’s [Heuristic Learning experiments](https://trinkle23897.github.io/beating-neural-nets/), I used coding agents to trace recognition errors, revise rules and retest on the same development recordings. The recognizer uses Kaldi GMM-HMMs, finite-state search, n-gram language models and hand-coded rescoring. Training data supplies statistical parameters. Inference runs offline on CPU without a neural network. The caller selects a language.

![English and Mandarin test results and package size breakdown](results.png)

The [570-line inference program](../../mini/) runs on this build's prepared models and native tools. It matched the original transcripts on 128 fresh WAV decodes and on all 9,796 saved acoustic lattices. Model preparation is separate from the three inference files.

## Full test results

Both runs used the same **9,362,913-byte** package. Speaker adaptation used the entire current recording, with no access to other recordings or reference transcripts. These are offline, utterance-level results. WER and CER divide total insertions, deletions and substitutions by the total reference length.

| Test split | Speakers | Recordings | Edits / reference units | Corpus error | Mean per clip | Exact clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [LibriSpeech test-clean](perwav-en.csv.gz) | 40 | 2,620 | 5,333 / 52,576 | **10.1434% WER** | 11.3137% | 816 |
| [AISHELL-1 test](perwav-zh.csv.gz) | 20 | 7,176 | 13,210 / 104,765 | **12.6092% CER** | 12.7027% | 2,711 |

Each full test includes 390 recordings used in earlier experiments. Excluding those IDs gives the following sensitivity check. The remaining recordings can still share speakers with the excluded recordings. These subsets do not constitute a new blind benchmark.

| Remaining subset | Recordings | Edits / reference units | Corpus error | Exact clips |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean | 2,230 | 4,480 / 44,501 | 10.0672% WER | 691 |
| AISHELL-1 test | 6,786 | 12,494 / 99,050 | 12.6138% CER | 2,555 |

### Cost of the smaller package

| Per-WAV evaluation | [99.91 MB v5](../#逐-wav-基线) | 9.36 MB | Change in percentage points |
| --- | ---: | ---: | ---: |
| LibriSpeech test-clean WER | 9.1163% | 10.1434% | +1.03 |
| AISHELL-1 test CER | 11.2767% | 12.6092% | +1.33 |

The builds differ in acoustic models, language tables, search and rescoring. The smaller build bundles native speech tools that v5 required separately. The comparison measures the whole change. It cannot isolate the effect of compression alone. The [English reranking demo](../../../../demos/asr/) uses a separate 50 MB development configuration.

## What makes it small

* The [pronunciation lexicon](../../small_lex_joint.py) stores shared spelling prefixes and reconstructs word-position labels from phone sequences. [Language tables](../../COMPACT.md#用短后缀预测英文四元组) use shorter suffixes to predict longer entries and store corrections.
* The recognizer reconstructs the search graphs on the user's machine. A single [native executable](../../small_native_build.py) provides the Kaldi and OpenFst commands.
* The English acoustic model uses 100 hours of training speech. Mandarin uses a single acoustic tree with 57,500 Gaussian components. [Development ablations](../../HL-ABLATIONS.md) describe which rules helped or hurt.

| Distribution file | Bytes |
| --- | ---: |
| English and Mandarin language models | 3,914,675 |
| Acoustic models and speaker transforms | 3,825,731 |
| Lexicons, graph data and auxiliary tables | 920,378 |
| Code, tools, recipes, license files and packaging | 702,129 |
| **Total** | **9,362,913** |

The generated bilingual cache adds **888,501,223 bytes** on this machine, counting hard-linked files once. Package plus cache totals 897,864,136 bytes. These are logical file sizes, separate from temporary build space and peak RAM. This build targets Apple silicon with macOS 26+, Python 3.12, NumPy and [host system libraries and commands](../../COMPACT.md#把语音工具装进同一个文件).

## Verify the numbers

This directory contains results and a [size inventory](size.json). The executable, test audio and generated search cache are excluded. From the repository root on `main` with the [project environment](../../../../README.md#在本机复现), run the following commands to verify counts without any models or audio.

```sh
D=experiments/asr/compact-scores
for lang in en zh
do
  .venv/bin/python -m experiments.asr.small_tradeoff "$lang" \
    "$D/9.36MB/perwav-$lang.csv.gz" "$D/9.36MB/perwav-$lang-hist.csv.gz" \
    --against "$D/v5/perwav-$lang.csv.gz" --budget 10000000
done
```

The speaker tables report reference units and edit counts. The [English](perwav-en-hist.csv.gz) and [Mandarin](perwav-zh-hist.csv.gz) histograms group recordings by sample, reference length and edit count. The [regression tests](../../test_compact_scores.py) bind both languages to the same package and cache digests and recompute the full and reduced scores.

<details>
<summary>Evaluation protocol and provenance</summary>

* Source revision [f9f6a0b](https://github.com/Zhuohao-Li/hl-agi/commit/f9f6a0bf473c6647f243ee91335dd9e7bb987ec4). Package SHA-256 `7ef249f9485a0b16b91b63bf5ff2740ec14f85dcab776d504cf39b95c7cbab50`.
* [LibriSpeech test-clean](https://www.openslr.org/12/) and [AISHELL-1 test](https://www.openslr.org/33/) use the repository’s pinned [official exports](../../kaldi_official.py) and [normalization](../../speech.py). [Per-WAV feature extraction](../../kaldi_independent.py) starts a fresh process for each file. Cached features must match the WAV bytes, configuration and native tools.
* English acoustic search was rerun using those checked features. Mandarin reused a previously saved, unscored acoustic search after checking the audio features, graph, acoustic parameters, transforms, native tools and every lattice file. Both final passes used this package’s decoder and language models. The scorer rejects missing predictions and checks the package and cache again before reading the references.
* As a cross-check, we replayed the final pass for both splits and compared all counts. We also ran the package’s `listen` command directly on 12 evenly spaced recordings per language (ordered by recording ID, including the first and last). All 24 transcripts matched the evaluation pipeline after tokenization.
* The [build notes](../../COMPACT.md) cover several variants. This one uses a shared English grammar with a 3,000,000-byte English budget and lattice quantization steps 185 / 420. Mandarin uses a single tree, sparse storage and lattice steps 240 / 500. These are the main and first-pass steps, respectively.

To rerun recognition, you need the exact package above, the source at `f9f6a0b`, a configured environment and the [prepared test sets](../../OFFICIAL.md). Set `PACKAGE` to the file path and `OUT` to a new directory. The following commands prepare the bilingual cache and repeat acoustic search for both languages. The cache digest can differ across installations because the generated files include local paths.

```sh
set -eu
mkdir "$OUT"
CACHE="$OUT/cache"
test "$(shasum -a 256 "$PACKAGE" | cut -d ' ' -f 1)" = 7ef249f9485a0b16b91b63bf5ff2740ec14f85dcab776d504cf39b95c7cbab50
.venv/bin/python -I "$PACKAGE" prepare "$CACHE"
.venv/bin/python -I "$PACKAGE" verify "$CACHE"
for lang in en zh
do
  .venv/bin/python -m experiments.asr.small_eval "$lang" \
    --split official --per-wav --nj 8 --package "$PACKAGE" --base "$CACHE/kaldi" \
    --work "$OUT/search-$lang" --output "$OUT/perwav-$lang.csv" \
    --histogram "$OUT/perwav-$lang-hist.csv"
done
```

</details>
