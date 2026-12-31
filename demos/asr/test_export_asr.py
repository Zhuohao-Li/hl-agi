"""The exported best edits must agree with the full competition at each slot."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from demos.asr.export import MARKER, embed, local_ids, winners


class Scores:
    weights = np.array([[0.5], [-1.0]])

    def pairs(self, bins):
        yield 0, 99, 1, [0.5], 0.49  # absent word stays absent
        yield 1, 5, 0, [0.2], 0.02
        yield 1, 4, 0, [0.5], 0.0  # highest in its bin
        yield 1, 8, 0, [0.5], 0.0  # tied later word cannot displace it
        yield 2, 2, 1, [-0.5], 0.0  # insert
        yield 3, 0, 1, [-0.5], 0.4  # delete
        yield 4, 8, 0, [0.5], -0.25  # zero margin, keep the leader


def test_filtered_bins_keep_offsets_and_strict_tie_breaks():
    bins = [[(x, 0.5)] for x in [0, 1, 0, 3, 1]]
    words = {1: "a", 2: "new", 3: "end", 4: "win", 5: "other", 8: "tie"}
    leaders, changes = winners(Scores(), bins, words)
    assert leaders == ["a", "", "end", "a"]
    assert changes == [[0, "win", 0.25], [1, "new", 0.5], [2, "", 0.9]]
    row, vocabulary = local_ids("id", 1, leaders, changes, ["win", "new", "a", "oov"])
    assert vocabulary == ["", "a", "end", "win", "new", "oov"]
    assert row[2] == [1, 0, 2, 1] and row[-1] == [3, 4, 1, 5]


def test_reexport_is_stable_and_escapes_script_end():
    html = Path(__file__).with_name("replay.html").read_text()
    data = json.loads(html.split(MARKER)[1].split("</script>")[0])
    assert embed(html, data) == html
    data["examples"] = {"untrusted": "</script>"}
    assert embed(html, data).count("</script>") == html.count("</script>")


def test_download_is_the_same_standalone_page():
    page = Path(__file__).with_name("replay.html")
    with ZipFile(page.with_suffix(".zip")) as archive:
        assert archive.namelist() == [page.name]
        assert archive.read(page.name) == page.read_bytes()
