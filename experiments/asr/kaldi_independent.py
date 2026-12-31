"""Evaluation features matching a fresh single-WAV listen per row."""

import hashlib
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_listen, kaldi_setup

BIN = kaldi_setup.BASE / "env/bin"
ENV = {
    "PATH": str(BIN),
    "LC_ALL": "C",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_LOCAL = re.compile(r"/[A-Za-z0-9_./-]+")


def _table(path):
    rows = {}
    for line in path.read_text().splitlines():
        key, value = line.split(maxsplit=1)
        if not _KEY.fullmatch(key) or key in rows:
            raise ValueError(f"Invalid or repeated key in {path}")
        rows[key] = value
    return rows


def _write(path, rows):
    path.write_text("".join(f"{key} {rows[key]}\n" for key in sorted(rows)))


def _inputs(data):
    wavs, utt, spk = (_table(data / key) for key in ("wav.scp", "utt2spk", "spk2utt"))
    if (
        not wavs
        or wavs.keys() != utt.keys()
        or len(utt) != len(spk)
        or any(spk.get(speaker) != key for key, speaker in utt.items())
    ):
        raise ValueError("Expected a separate speaker key per utterance")
    # Kaldi scp permits shell pipes and byte offsets. Accept plain local WAVs only.
    for value in wavs.values():
        path = Path(value)
        if not _LOCAL.fullmatch(value) or path.suffix.lower() != ".wav" or not path.is_file():
            raise ValueError("Expected a plain absolute WAV path")
        kaldi_listen._validate(path)
    return wavs, utt, spk


def _digest(wavs, config, pitch_config=None, *, native=None):
    result = hashlib.sha256(config.read_bytes())
    if pitch_config is not None:
        pitch = hashlib.sha256(pitch_config.read_bytes()).digest()
        result = hashlib.sha256(b"MFCC+pitch\0" + result.digest() + pitch)
    if native is not None:
        from . import small_native

        # A different build of the same tool can round feature values differently.
        # A cache made by an external Kaldi must not stand in for this executable.
        result.update(b"\0native\0")
        program = native / small_native.BIN
        for file in (program, native / small_native.LIB):
            if file.resolve() != file:
                raise ValueError("Linked native speech binary")
            with file.open("rb") as stream:
                result.update(hashlib.file_digest(stream, "sha256").digest())
        for name in small_native.COMMANDS:
            link = program.parent / name
            if not link.is_symlink() or link.readlink() != Path(program.name):
                raise ValueError(f"Unexpected native command {name}")
    for key in sorted(wavs):
        result.update(key.encode() + b"\0")
        with Path(wavs[key]).open("rb") as stream:
            result.update(hashlib.file_digest(stream, "sha256").digest())
    return result.hexdigest()


def _archives(folder):
    """Bind the produced matrices, statistics and byte offsets to their WAVs."""
    result = hashlib.sha256((folder / "source.sha256").read_bytes())
    for name in ("feats.scp", "feats.ark", "cmvn.scp", "cmvn.ark"):
        with (folder / name).open("rb") as stream:
            result.update(hashlib.file_digest(stream, "sha256").digest())
    return result.hexdigest()


def verify(folder):
    folder = Path(folder).resolve()
    stamp = folder / "archives.sha256"
    if not stamp.is_file() or stamp.read_text().strip() != _archives(folder):
        raise ValueError("Missing or changed independent feature archives")
    # A copied SCP still contains the original absolute paths. Check that the
    # decoder will read the two archives whose hashes were actually verified.
    for name, keys in (("feats", "utt2spk"), ("cmvn", "spk2utt")):
        offsets = _table(folder / f"{name}.scp")
        archive = folder / f"{name}.ark"
        length = archive.stat().st_size
        if not offsets or offsets.keys() != _table(folder / keys).keys():
            raise ValueError(f"Mismatched {name} keys")
        for record in offsets.values():
            path, _, offset = record.rpartition(":")
            if path != str(archive) or not offset.isdecimal() or int(offset) >= length:
                raise ValueError(f"Invalid or nonlocal {name} archive offset")


def prepare(data, target, config, *, pitch_config=None, reuse=False, native=None):
    """Preserve anonymized IDs. Never import annotations or existing features."""
    if not reuse and (target.exists() or target.is_symlink()):
        raise FileExistsError(target)
    target = target.resolve()
    if not _LOCAL.fullmatch(str(target)):
        raise ValueError("Expected a simple Kaldi output path")
    wavs, utt, spk = _inputs(data)
    config = config.resolve(strict=True)
    if pitch_config is not None:
        pitch_config = pitch_config.resolve(strict=True)
    if native is not None:
        native = Path(native).resolve(strict=True)
    digest = _digest(wavs, config, pitch_config, native=native)
    binaries = native / "bin" if native is not None else BIN
    env = {**ENV, "PATH": str(binaries)}
    tables = {"wav.scp": wavs, "utt2spk": utt, "spk2utt": spk}
    if reuse:
        if (target / "source.sha256").read_text().strip() != digest or any(
            _table(target / name) != rows for name, rows in tables.items()
        ):
            raise ValueError("Changed source recordings, groups or feature config")
        verify(target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as stage:
        work = Path(stage) / "data"
        work.mkdir()

        def run(tool, *args, stdin=b"", stdout=subprocess.DEVNULL):
            return subprocess.run(
                [binaries / tool, *args],
                input=stdin,
                stdout=stdout,
                stderr=subprocess.PIPE,
                cwd=work,
                env=env,
                check=True,
            )

        for name, rows in tables.items():
            _write(work / name, rows)
        # Each WAV starts its own dither RNG and, in Mandarin, delta-pitch noise.
        raw = work / "raw.ark"
        with raw.open("wb") as stream:
            for key, path in sorted(wavs.items()):
                run(
                    "compute-mfcc-feats",
                    f"--config={config}",
                    "scp:-",
                    "ark:-",
                    stdin=f"{key} {path}\n".encode(),
                    stdout=stream,
                )
        if pitch_config is not None:
            # Match make_mfcc_pitch.sh. The combined pitch tool differs numerically.
            pitch = work / "pitch.ark"
            with pitch.open("wb") as stream:
                for key, path in sorted(wavs.items()):
                    result = run(
                        "compute-kaldi-pitch-feats",
                        f"--config={pitch_config}",
                        "scp:-",
                        "ark:-",
                        stdin=f"{key} {path}\n".encode(),
                        stdout=subprocess.PIPE,
                    )
                    run(
                        "process-kaldi-pitch-feats",
                        "ark:-",
                        "ark:-",
                        stdin=result.stdout,
                        stdout=stream,
                    )
            run(
                "paste-feats",
                "--length-tolerance=2",
                "ark:raw.ark",
                "ark,s,cs:pitch.ark",
                "ark:joined.ark",
            )
            pitch.unlink()
            (work / "joined.ark").replace(raw)
        run("copy-feats", "--compress=true", "ark:raw.ark", "ark,scp:feats.ark,feats.scp")
        raw.unlink()
        run(
            "compute-cmvn-stats",
            "--spk2utt=ark:spk2utt",
            "scp:feats.scp",
            "ark,scp:cmvn.ark,cmvn.scp",
        )
        for name, expected in (("feats", utt), ("cmvn", spk)):
            scp = work / f"{name}.scp"
            rows = _table(scp)
            if rows.keys() != expected.keys() or any(
                not re.fullmatch(rf"{name}\.ark:[0-9]+", value) for value in rows.values()
            ):
                raise ValueError(f"Incomplete or malformed {name} archive")
            _write(scp, {key: target / value for key, value in rows.items()})
        if _digest(wavs, config, pitch_config, native=native) != digest:
            raise ValueError("Inputs changed while extracting features")
        (work / "source.sha256").write_text(digest + "\n")
        (work / "archives.sha256").write_text(_archives(work) + "\n")
        work.rename(target)
    return target
