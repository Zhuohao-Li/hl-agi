import pytest

from experiments.asr import kaldi_causal_eval as replay


def test_confirm_groups_follow_speaker_and_original_order():
    ids = {f"{i}-{j}": f"{i}-1-000{j}" for j in (2, 0, 1) for i in range(100, 140)}
    groups = replay.sessions("en", "confirm", ids)
    assert groups == [[f"{i}-{j}" for j in range(3)] for i in range(100, 140)]
    ids["100-1"] = ids["100-0"]
    with pytest.raises(ValueError, match="Repeated"):
        replay.sessions("en", "confirm", ids)


def test_check_first_predictions_before_opening_references(tmp_path, monkeypatch):
    data = tmp_path / "zh/data/dev"
    data.mkdir(parents=True)
    (data / "id_map.tsv").write_text("".join(f"x{i} BAC009S0723W{i:04d}\n" for i in range(12)))

    def decode(root, scp, groups):
        return {k: [str(len(group))] for group in groups for k in group}

    monkeypatch.setattr(replay.kaldi_causal, "decode", decode)
    with pytest.raises(ValueError, match="First transcript"):
        replay.evaluate("zh", "dev", tmp_path)
    with pytest.raises(ValueError, match="dev or confirm"):
        replay.evaluate("zh", "blind", tmp_path)
