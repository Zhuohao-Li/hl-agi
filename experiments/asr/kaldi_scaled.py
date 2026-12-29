"""Small language-specific rules for the first speech expansion."""

from .kaldi_fusion import Source, session

SYSTEM = {"en": "scale", "zh": "scale"}


def predict(root, split, lang):
    if lang == "zh":
        sources = {Source(root, "direct", 18, 1.5): 1}
    elif lang == "en":
        sources = {Source(root, "full", 18): 2, Source(root, "vox"): 1, Source(root, "adapt"): 1}
    else:
        raise ValueError("Expected en or zh")
    with session(root, split) as engine:
        return engine.blend(sources)
