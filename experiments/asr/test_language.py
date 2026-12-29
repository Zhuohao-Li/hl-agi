"""Language costs and phrase decoding on synthetic frame costs only."""

import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr.language import Lexicon, fit_pairs


def _model(lang="en"):
    words = [(1,), (1,), (2,), (3,)]
    counts = np.array([50, 25, 20, 905])
    return SimpleNamespace(
        lang=lang,
        entries=list(zip(("sea", "see", "you", "home"), words, counts.tolist(), strict=True)),
        prior=np.log(counts.sum() / counts),
        words=words,
    )


def _emissions(*states):
    result = np.full((len(states), 4), 100, dtype=np.float32)
    result[np.arange(len(states)), states] = 0
    return result


@pytest.mark.parametrize(("lang", "insertion", "lm"), [("en", -4, 8), ("zh", 14, 10)])
def test_defaults_and_custom_costs(lang, insertion, lm):
    model = _model(lang)
    np.testing.assert_allclose(Lexicon(model).penalty, insertion + lm * model.prior)
    np.testing.assert_allclose(Lexicon(model, penalties=(2, 3)).penalty, 2 + 3 * model.prior)


def test_context_selects_homophone_only_when_consecutive():
    model = _model()
    train = [["see", "you"]] * 5
    payload = fit_pairs(model.entries, train)
    assert len(zlib.decompress(payload)) == 5
    plain = Lexicon(model, penalties=(5, 1))
    phrases = Lexicon(model, payload, penalties=(5, 1))
    assert plain.predict(_emissions(1, 2)) == ["sea", "you"]
    assert phrases.predict(_emissions(1, 2)) == ["see", "you"]
    assert phrases.predict(_emissions(1, 0, 2)) == ["sea", "you"]
    assert phrases.predict(_emissions(1, 2, 1, 2)) == ["see", "you", "see", "you"]
    assert model.words == plain.words


def test_skip_unknowns_singletons_and_utterance_boundaries():
    model = _model()
    train = [["see", "unknown", "you"], ["see"], ["you"]] * 3 + [["see", "you"]]
    payload = fit_pairs(model.entries, train)
    assert zlib.decompress(payload) == b""
    assert Lexicon(model, payload).words == model.words


def test_pair_limit_and_order_are_reproducible():
    model = _model()
    rows = [["see", "you"]] * 5 + [["sea", "home"]] * 15
    data = fit_pairs(model.entries, rows, limit=1)
    assert data == fit_pairs(model.entries, reversed(rows), limit=1)
    assert len(zlib.decompress(data)) == 5
    assert zlib.decompress(fit_pairs(model.entries, rows, limit=0)) == b""
    with pytest.raises(ValueError):
        fit_pairs(model.entries, rows, limit=-1)


@pytest.mark.parametrize(
    "payload", [b"bad", zlib.compress(b"shorter"), zlib.compress(bytes([4, 0, 0, 0, 1]))]
)
def test_invalid_payload(payload):
    with pytest.raises(ValueError, match="pair"):
        Lexicon(_model(), payload)
