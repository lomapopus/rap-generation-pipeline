"""Run the existing classifier against saved candidates."""

import re

from .rhyme import rhyme_score, stress_lexicon
from ..runs import verify_sha256


def score_candidates(rows, classifier_path, cache, config):
    verify_sha256(classifier_path, config["classifier_sha256"])
    clean = [row for row in rows if row["status"] == "ok" and re.search(r"\w", row["text"])]
    if not clean:
        return None

    import joblib

    from analyzer import predict_fragments
    from embeddings import EncoderConfig, TextEncoder

    bundle = joblib.load(classifier_path)
    lexicon = stress_lexicon([row["text"] for row in clean], cache)
    encoder = TextEncoder(EncoderConfig(**bundle["encoder"]), device="cpu", local_files_only=False,
                          threads=config["threads"], cache_dir=cache / "frida")
    for row, prediction in zip(clean, predict_fragments(bundle, [row["text"] for row in clean],
                                                        encoder=encoder), strict=True):
        probability = prediction["probabilities"][row["artist"]]
        rhymes = rhyme_score(row["text"], lexicon)
        row.update(classified_as=prediction["artist"], probabilities=prediction["probabilities"],
                   artist_probability=probability, rhyme=rhymes,
                   score=config["artist_weight"] * probability + config["rhyme_weight"] * rhymes["score"])
    return bundle["encoder"]
