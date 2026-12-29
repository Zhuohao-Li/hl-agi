import numpy as np
import pytest
from PIL import Image

from experiments.cifar import demo_rules


@pytest.fixture
def model(tmp_path, monkeypatch):
    path = tmp_path / "local.bin"
    path.write_bytes(b"weights")
    monkeypatch.setattr(demo_rules, "DEFAULT_MODEL", path)
    monkeypatch.setattr(demo_rules, "class_names", lambda: [f"class_{i}" for i in range(100)])
    calls = []

    class FakeRules:
        def __init__(self, data):
            assert data == b"weights"

        def scores(self, images):
            assert images.shape == (1, 3, 32, 32) and images.dtype == np.uint8
            calls.append(images[0])
            scores = np.zeros((1, 100), dtype=np.int32)
            scores[0, [7, 4, 42, 12, 1]] = [15, 15, 20, 10, 5]
            return scores

    monkeypatch.setattr(demo_rules, "Rules", FakeRules)
    return path, calls


def test_test_row_is_ranked_before_reading_label(model, monkeypatch, capsys):
    _, calls = model

    class Labels:
        def __getitem__(self, row):
            assert row == 1 and len(calls) == 1
            return 99

    def load(split):
        assert split == "test"
        images = np.zeros((2, 3, 32, 32), dtype=np.uint8)
        images[1] = 123
        return images, Labels()

    monkeypatch.setattr(demo_rules, "load", load)
    demo_rules.main(["--index", "1"])
    assert np.all(calls[0] == 123)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[1:-1]] == [
        "class_42",
        "class_4",
        "class_7",
        "class_12",
        "class_1",
    ]
    assert lines[-1].endswith("true class: class_99")


def test_picture_needs_no_test_rows(model, monkeypatch, capsys):
    path, calls = model
    monkeypatch.setattr(demo_rules, "load", lambda split: pytest.fail("Unexpected dataset load"))
    monkeypatch.setattr(demo_rules, "DEFAULT_MODEL", path.with_suffix(".missing"))
    picture = path.with_suffix(".png")
    Image.new("RGB", (64, 32), "red").save(picture)
    demo_rules.main(["--model", str(path), "--image", str(picture)])
    assert np.all(calls[0][0] == 255) and not calls[0][1:].any()
    assert "true class" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "args", [["--index", "-1"], ["--index", "10000"], ["--index", "0", "--image", "x.png"]]
)
def test_reject_invalid_source(args, model):
    with pytest.raises(SystemExit) as exc:
        demo_rules.main(args)
    assert exc.value.code == 2
