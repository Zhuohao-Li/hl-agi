"""Fetch the four files needed to replay the published Unitree policies."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REVISION = "e474aa969ba603e232554e2f2ac97b1f5824fb5d"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "pen"
FILES = {
    "eval.py": "9130a1f182bdc7e12cc4635c536236ebbe925ad14209e1d6a874ff2af6d86205",
    "365b.py": "03f54aafa3c4c2de609832a572a0e46242929403bbbad74af00d6ce09f8cab3b",
    "365b-thick.py": "856e02999b8ace66e52a9cb970f21fcc03d5f7cbc7e811b0c8d4696e3ff6c19e",
    "scene.npz": "04d32013c179d2f3272e0d4bb07e473465a25f9193ab30be94ae449903fd22cc",
}


def source(name):
    # raw.githubusercontent.com returns an LFS pointer for the compiled hand.
    host = (
        "media.githubusercontent.com/media" if name == "scene.npz" else "raw.githubusercontent.com"
    )
    return f"https://{host}/Trinkle23897/beating-neural-nets/{REVISION}/unitree/{name}"


def verify(directory=CACHE):
    for name, digest in FILES.items():
        path = directory / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or modified {path}. Run experiments/pen/prepare.py first.")


def prepare(directory=CACHE):
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = directory / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        print(f"Fetching {name}", flush=True)
        with urlopen(source(name), timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        path.write_bytes(data)
    verify(directory)


if __name__ == "__main__":
    prepare()
    print(f"Verified {REVISION} in {CACHE}")
