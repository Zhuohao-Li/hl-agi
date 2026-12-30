"""Copy the local Kaldi scripts needed by the bilingual SAT recognizer."""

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
