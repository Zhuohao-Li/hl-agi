"""Copy the local Kaldi scripts needed by the bilingual SAT recognizer."""

import lzma
import shutil
from pathlib import Path

# Keep the original tree so kaldi_setup.configure works without a Kaldi checkout.
# decode_fmllr starts decode.sh, both of which run lattice diagnostics.
FILES = (
    "COPYING",
    "egs/aishell/s5/conf/mfcc.conf",
    "egs/aishell/s5/conf/pitch.conf",
    "egs/librispeech/s5/conf/mfcc.conf",
    *(
        f"egs/wsj/s5/{name}"
        for name in (
            "steps/make_mfcc.sh",
            "steps/make_mfcc_pitch.sh",
            "steps/compute_cmvn_stats.sh",
            "steps/decode.sh",
            "steps/decode_fmllr.sh",
            "steps/diagnostic/analyze_lats.sh",
            "steps/diagnostic/analyze_phone_length_stats.py",
            "steps/diagnostic/analyze_lattice_depth_stats.py",
            "utils/mkgraph.sh",
            "utils/run.pl",
            "utils/parse_options.sh",
            "utils/create_data_link.pl",
            "utils/validate_data_dir.sh",
            "utils/validate_text.pl",
            "utils/split_data.sh",
            "utils/split_scp.pl",
            "utils/filter_scps.pl",
            "utils/spk2utt_to_utt2spk.pl",
            "utils/utt2spk_to_spk2utt.pl",
        )
    ),
)
BLOCK = "recipes/wsj.xz"
SCRIPTS = tuple(f"recipes/{name}" for name in FILES if name.startswith("egs/wsj/s5/"))


def collect(assets):
    """Share one dictionary across the fixed WSJ scripts. Keep notices and configs visible."""
    if (assets / BLOCK).exists():
        raise ValueError("Reserved recipe archive name")
    paths = [assets / name for name in SCRIPTS]
    if not all(p.is_file() and not p.is_symlink() for p in paths):
        return None
    parts = [p.read_bytes() for p in paths]
    if any(not part or b"\0" in part for part in parts):
        return None
    return lzma.compress(b"\0".join(parts))


def restore(data, work):
    """The application supplies every destination path, in a fixed order."""
    parts = lzma.decompress(data, format=lzma.FORMAT_XZ).split(b"\0")
    if len(parts) != len(SCRIPTS) or not all(parts):
        raise ValueError("Invalid WSJ script archive")
    for name, content in zip(SCRIPTS, parts, strict=True):
        path = work / name
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(content)
        path.chmod(0o755)


def pack(source: Path, output: Path) -> Path:
    """Materialize the script closure, including the target of utils/run.pl."""
    source = source.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(output)
    for name in FILES:
        original = (source / name).resolve(strict=True)
        if not original.is_relative_to(source):
            raise ValueError(f"Recipe file outside Kaldi source: {name}")
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(original, target)
    return output
