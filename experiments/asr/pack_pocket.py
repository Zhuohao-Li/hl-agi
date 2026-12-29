"""Build reproducible, source-only Python applications for offline recognition."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

SOURCE = Path(__file__).resolve().parent
CACHE = SOURCE.parents[1] / ".cache" / "asr"
MODULES = {
    "pocket": ("pocket", "listen", "balance", "variants", "robust_costs"),
    "commands": (
        "commands",
        "acoustic",
        "arpabet",
        "articulation",
        "book",
        "english_rules",
        "mandarin_rules",
        "match",
        "online_match",
        "pinyin_rules",
        "pronounce",
        "tones",
        "word_path",
    ),
}


def archive(app="pocket"):
    """Copy the original source files without voices, user data or bytecode."""
    # The command rules import experiments.asr.pronounce by its full path.
    package = "experiments.asr" if app == "commands" else "asr"
    folder = package.replace(".", "/")
    files = {
        "__main__.py": f"from {package}.{app} import main\nmain()\n".encode(),
        f"{folder}/__init__.py": b"",
    }
    if app == "commands":
        files["experiments/__init__.py"] = b""
    for module in MODULES[app]:
        files[f"{folder}/{module}.py"] = (SOURCE / f"{module}.py").read_bytes()
    data = BytesIO()
    with ZipFile(data, "w") as output:
        for name in sorted(files):
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            output.writestr(info, files[name], compress_type=ZIP_DEFLATED, compresslevel=9)
    return data.getvalue()


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in MODULES:
        path = CACHE / f"{name}.pyz"
        size = path.write_bytes(archive(name))
        print(path, size, "bytes")


if __name__ == "__main__":
    main()
