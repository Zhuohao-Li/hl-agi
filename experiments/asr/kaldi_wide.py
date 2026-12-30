"""Fit the second expansion from pinned training shards and verified alignments."""

import argparse

from . import kaldi_audit, kaldi_confirm, kaldi_expand


def check(lang, additions, training, evaluation):
    extra = kaldi_audit.inventory(lang, ((p, key) for p, _, _, key in additions))
    if any(training.overlap(extra)[:2]):
        raise ValueError("Repeated recording in training audio")
    if any(extra.overlap(evaluation)):
        raise ValueError("Recording or speaker shared with evaluation")
    return extra.counts()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("en", "zh"))
    parser.add_argument("stage", choices=("prepare", "align", "fit", "all"))
    parser.add_argument("--nj", type=int, default=9)
    parser.add_argument("--shards", type=int, help="Number of AISHELL training shards")
    args = parser.parse_args()
    lang = args.lang
    if (
        args.nj < 1
        or (lang == "en" and args.shards is not None)
        or (lang == "zh" and args.shards not in (8, 35))
    ):
        parser.error("Specify positive jobs and, only for Mandarin, 8 or 35 shards")
    name = "corpus" if args.shards == 35 else "wide"
    gaussians = 36000 if args.shards == 8 else 48000
    more = None
    if args.stage in ("prepare", "all"):
        if lang == "en":
            from . import libri_rest

            more = libri_rest.records()
        else:
            from . import aishell_rest

            more = aishell_rest.records(args.shards)
        training, parts, _ = kaldi_audit.audit(lang)
        confirm = ((p, k) for p, _, language, k in kaldi_confirm.records() if language == lang)
        parts["confirm"] = kaldi_audit.inventory(lang, confirm)
        print(
            "Extra IDs, PCM and speakers",
            check(lang, more, training["scale"], kaldi_audit._combined(parts)),
            flush=True,
        )
    kaldi_expand.fit(
        kaldi_expand.BASE, lang, args.stage, args.nj, name=name, more=more, gaussians=gaussians
    )


if __name__ == "__main__":
    main()
