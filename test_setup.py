"""Check that the environment can run the project's retrieval experiments.

Run from the repository root:
    python test_setup.py            # quick checks (no big model download)
    python test_setup.py --dense    # also load BGE-M3 (~2.3 GB download the first time)
"""

import argparse
import platform
import random
import sys
import time

SEED = 42  # fixed seed so any randomness gives the same result every run


def check_python() -> None:
    """Print the Python version and fail if it is older than 3.10."""
    print(f"Python {platform.python_version()} on {platform.system()}")
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is required.")


def check_imports() -> None:
    """Import every core package and print its version."""
    import numpy
    import pandas
    import rank_bm25  # noqa: F401  (has no __version__ attribute)
    import sentence_transformers
    import torch

    print(f"numpy {numpy.__version__}")
    print(f"pandas {pandas.__version__}")
    print(f"torch {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    print(f"sentence-transformers {sentence_transformers.__version__}")
    print("rank_bm25 imported OK")


def set_seeds(seed: int = SEED) -> None:
    """Fix random seeds in Python, NumPy and PyTorch for reproducibility."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# A tiny toy corpus: 3 Nepali "documents" in Devanagari.
DOCS = [
    "काठमाडौं नेपालको राजधानी हो।",       # Kathmandu is the capital of Nepal.
    "सगरमाथा संसारको सबैभन्दा अग्लो हिमाल हो।",  # Everest is the tallest mountain.
    "दशैं नेपालको सबैभन्दा ठूलो चाड हो।",     # Dashain is Nepal's biggest festival.
]
QUERY = "नेपालको राजधानी कुन हो?"  # "What is the capital of Nepal?" -> correct doc is index 0


def check_bm25() -> None:
    """Run BM25 on the toy corpus and check that the correct document ranks first.

    BM25 is keyword search: it scores a document higher when it shares
    words with the query, especially rare words (like "राजधानी").
    """
    from rank_bm25 import BM25Okapi

    # Simple whitespace tokenisation; strip punctuation so "हो।" matches "हो".
    def tokenize(text: str) -> list[str]:
        return text.replace("।", " ").replace("?", " ").split()

    bm25 = BM25Okapi([tokenize(d) for d in DOCS])
    scores = bm25.get_scores(tokenize(QUERY))
    best = int(scores.argmax())
    print(f"BM25 scores: {[round(float(s), 3) for s in scores]} -> top doc {best}")
    assert best == 0, "BM25 should rank the Kathmandu document first"


def check_dense() -> None:
    """Load BGE-M3 and check it ranks the correct document first.

    A dense model turns each text into a vector (a list of numbers) so that
    texts with similar meaning get similar vectors. We compare the query
    vector with each document vector using cosine similarity.
    """
    from sentence_transformers import SentenceTransformer

    start = time.perf_counter()
    model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    print(f"Loaded BGE-M3 in {time.perf_counter() - start:.1f}s")

    # normalize_embeddings=True makes dot product equal to cosine similarity.
    doc_vecs = model.encode(DOCS, normalize_embeddings=True)
    query_vec = model.encode([QUERY], normalize_embeddings=True)[0]
    scores = doc_vecs @ query_vec
    best = int(scores.argmax())
    print(f"Dense scores: {[round(float(s), 3) for s in scores]} -> top doc {best}")
    assert best == 0, "BGE-M3 should rank the Kathmandu document first"


# The same question typed three ways (written by the project author, not generated).
SCRIPT_QUERIES = {
    "devanagari": "नेपालको राजधानी कुन हो?",
    "romanized": "nepal ko rajdhani kun ho?",
    "mixed": "nepal ko capital kun ho?",
}


def check_scripts() -> None:
    """Score one question in Devanagari, Romanized and Mixed form with BGE-M3.

    This is an observation, not a pass/fail test: we only print the scores
    and the top document so we can see whether typing style changes the result.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    doc_vecs = model.encode(DOCS, normalize_embeddings=True)

    for form, query in SCRIPT_QUERIES.items():
        query_vec = model.encode([query], normalize_embeddings=True)[0]
        scores = doc_vecs @ query_vec  # cosine similarity with each document
        best = int(scores.argmax())
        # Gap = how far ahead the correct doc (0) is of the best wrong doc.
        gap = float(scores[0] - max(scores[1:]))
        print(
            f"{form:<11} {query!r:<30} scores={[round(float(s), 3) for s in scores]} "
            f"top doc={best} gap={gap:+.3f}"
        )


def main() -> None:
    """Run all setup checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true", help="also test BGE-M3")
    args = parser.parse_args()

    check_python()
    check_imports()
    set_seeds()
    check_bm25()
    if args.dense:
        check_dense()
        check_scripts()
    else:
        print("Skipped dense model check (run with --dense).")
    print("All checks passed.")


if __name__ == "__main__":
    main()
