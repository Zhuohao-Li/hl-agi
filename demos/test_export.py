import json
import math

import pytest

from demos.export import OUTPUT, SEEDS, record
from hl import pendulum, reacher
from hl.core import Start, evaluate


@pytest.mark.parametrize(
    "task, policy",
    [
        (pendulum, pendulum.Tilt),
        (pendulum, pendulum.Balance),
        (reacher, reacher.Reach),
        (reacher, reacher.Steer),
    ],
)
def test_recorded_score_is_the_actual_episode_return(task, policy):
    episode = evaluate(task.make_env, policy, Start(5))
    trace = record(task, policy, 5)
    assert len(trace["frames"]) == episode.steps + 1
    assert trace["frames"][0][0] == 0
    assert trace["frames"][-1][0] == pytest.approx(episode.score, abs=1e-6)
    assert trace["terminated"] == episode.terminated


def test_published_data_is_paired_and_complete():
    trace = OUTPUT.read_text().removeprefix("const TRACES = ").removesuffix(";\n")
    data = json.loads(trace)
    for task in ("pendulum", "reacher"):
        assert set(data[task]["seeds"]) == {str(seed) for seed in SEEDS}
        for first, second in data[task]["seeds"].values():
            assert first["frames"][0] == second["frames"][0]
            for run in (first, second):
                if task == "reacher":
                    for _, x, y, tip_x, tip_y, *_ in run["frames"]:
                        assert math.hypot(x, y) == pytest.approx(0.1, abs=1e-6)
                        assert math.hypot(x - tip_x, y - tip_y) == pytest.approx(0.11, abs=2e-6)
                elif run["terminated"]:
                    assert abs(run["frames"][-1][2]) > 0.2


def test_github_preview_matches_the_offline_replay():
    from xml.etree import ElementTree

    from demos.preview import render

    svg = render()
    assert OUTPUT.with_name("preview.svg").read_text() == svg
    texts = ElementTree.fromstring(svg).findall(".//{*}text")
    assert [t.text for t in texts if t.text.endswith(" cm")] == ["27.37 cm", "0.35 cm"]
