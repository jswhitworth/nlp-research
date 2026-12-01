"""Download the pinned WordNet 3.0 archive into data/ontokit/wordnet/ (git-ignored).

Usage: uv run python scripts/download_wordnet.py [--force]
The URL, nltk_data commit and sha256 are pinned in src/ontokit/ir/io/wordnet.py.
"""

import sys

from ontokit.ir.io import wordnet

if __name__ == "__main__":
    path = wordnet.download(force="--force" in sys.argv[1:])
    print(f"WordNet {wordnet.WORDNET_VERSION} (nltk_data {wordnet.NLTK_DATA_COMMIT[:12]}) at {path}")
