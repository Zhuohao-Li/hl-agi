import csv
import json

import pytest

from demos.export_breakout import OUTPUT, SOURCE, export


def test_export_aligns_every_policy_with_the_article_openings():
    script = export()
    assert OUTPUT.read_text(encoding="utf-8") == script
    assert script.startswith("window.BREAKOUT = ") and script.endswith(";\n")
    assert script.count("\n") == 1
    data = json.loads(script.removeprefix("window.BREAKOUT = ").removesuffix(";\n"))
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    assert list(data["policies"]) == list(dict.fromkeys(row["policy"] for row in rows))
    assert len(data["starts"]) == 31
    for name, runs in data["policies"].items():
        source = [row for row in rows if row["policy"] == name]
        for opening, run, row in zip(data["starts"], runs, source, strict=True):
            assert opening == {"noops": int(row["noops"]), "seed": int(row["seed"])}
            assert run == {field: float(row[field]) for field in ("score", "steps", "frames")}


def test_reference_cannot_substitute_for_planner(tmp_path):
    path = tmp_path / "no-planner.csv"
    path.write_text(SOURCE.read_text().replace(",planner,", ",other,"), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing policy 'planner'"):
        export(path)
