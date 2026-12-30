"""Run the seed control on the nested blind subset with the official features.

Keep the official utterance and speaker keys until recognition is complete.
No labels, corpus IDs, raw audio or previous lattices enter the workspace.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from . import (
    kaldi_audit,
    kaldi_blind,
    kaldi_compare,
    kaldi_decode,
    kaldi_large,
    kaldi_paired,
    kaldi_refresh,
    kaldi_rescore,
    kaldi_vox,
)


def _subset(source, work, lang):
    """Select existing SCP entries by pinned row number. Never regenerate MFCCs."""
    directory = source / "data/official"
    target = work / "data/control"
    target.mkdir(parents=True)
    speakers = kaldi_audit._table(directory / "utt2spk")
    groups = kaldi_audit._table(directory / "spk2utt")
    selected = {}
    indices = (index for language, index in kaldi_blind._manifest() if language == lang)
    for i, index in enumerate(indices):
        speaker = f"official-{lang}-{index:04d}"
        utt = f"{speaker}-{index:06d}"
        if utt in selected or speakers.get(utt) != speaker or groups.get(speaker) != utt:
            raise ValueError("Expected distinct official utterances with isolated speakers")
        selected[utt] = f"blind-{lang}-{i:03d}-{i:06d}"
    if not selected:
        raise ValueError("Empty blind subset")
    utterances = sorted(selected)
    ids = [speakers[utt] for utt in utterances]
    for name, keys, table in (
        ("utt2spk", utterances, speakers),
        ("spk2utt", ids, groups),
        ("feats.scp", utterances, kaldi_audit._table(directory / "feats.scp")),
        ("cmvn.scp", ids, kaldi_audit._table(directory / "cmvn.scp")),
    ):
        if not set(keys).issubset(table):
            raise ValueError(f"Incomplete official {name}")
        (target / name).write_text("".join(f"{key} {table[key]}\n" for key in keys))
    return selected


def _inputs(source, work, lang):
    sat = Path("exp/sat")
    files = ("tree", "final.mat", "final.mdl", "final.alimdl", "splice_opts", "cmvn_opts")
    graphs = ("direct", "lm3", "words") if lang == "zh" else ("direct",)
    lms = ("lm3", "dense") if lang == "zh" else ("books", "large")
    paths = [Path("path.sh"), Path("utils"), Path("steps")]
    paths.extend(sat / name for name in files)
    paths.extend(sat / f"graph_{name}" for name in graphs)
    paths.extend(Path("data") / f"lang_{name}" for name in lms)
    for path in paths:
        kaldi_refresh.link(source / path, work / path)
    if lang == "en":
        for name, digest in kaldi_vox.FILES.items():
            src = source.parent / "voxforge" / name
            if kaldi_vox._hash(src) != digest:
                raise ValueError("Unexpected local VoxForge model")
            kaldi_refresh.link(src, work.parent / "voxforge" / name)
    return graphs


def _predict(work, lang, keys, nj):
    if lang == "en":
        kaldi_large.rescore(work, "control")
        kaldi_vox.decode(work, "control", nj=nj)
        return kaldi_paired.original(work, "control", lang)
    kaldi_rescore.rescore(work, "sat", "control", lm="dense")
    # Same settings as kaldi_paired.original. Reject a missing stream before
    # voting, as the union of partial streams can hide missing utterances.
    streams = (
        kaldi_compare.predict(work, lang, "control", "direct"),
        kaldi_compare.predict(work, lang, "control", "words", (15, 0, 0)),
        kaldi_compare.predict(work, lang, "control", "dense", (12, -0.5, 0)),
    )
    if any(stream.keys() != keys for stream in streams):
        raise ValueError("Incomplete Mandarin control stream")
    return kaldi_compare.combine(*streams)


def original(base, lang, nj=8):
    """Return complete hypotheses keyed like the existing independent blind export."""
    if lang not in ("en", "zh") or nj < 1:
        raise ValueError("Expected en or zh and positive job count")
    source = Path(base).resolve() / lang
    with TemporaryDirectory() as temp:
        work = Path(temp).resolve() / lang
        selected = _subset(source, work, lang)
        jobs = min(len(selected), nj)
        for graph in _inputs(source, work, lang):
            kaldi_decode.decode(work, "sat", graph, "control", sat=True, nj=jobs)
        output = _predict(work, lang, selected.keys(), jobs)
        if output.keys() != selected.keys():
            raise ValueError("Incomplete seed control predictions")
        return {alias: output[utt] for utt, alias in selected.items()}
