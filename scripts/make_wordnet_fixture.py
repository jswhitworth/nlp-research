"""Regenerate tests/ontokit/fixtures/wordnet_feline.json from the pinned WordNet download.

Usage: uv run python scripts/make_wordnet_fixture.py [root synset] [output path]
The fixture is a small extract of WordNet 3.0, redistributed under the WordNet licence
(tests/ontokit/fixtures/WORDNET_LICENSE), so tests need no download.
"""

import json
import sys
from pathlib import Path

from ontokit.ir.io import wordnet

if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "feline.n.01"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "tests/ontokit/fixtures/wordnet_feline.json")
    synsets = wordnet.collect_subtree(wordnet.NltkWordNet(), root)
    out.write_text(json.dumps({
        "wordnet_version": wordnet.WORDNET_VERSION,
        "nltk_data_commit": wordnet.NLTK_DATA_COMMIT,
        "license": "WordNet 3.0 Copyright 2006 by Princeton University. See WORDNET_LICENSE.",
        "root": root,
        "synsets": wordnet.synset_dump(synsets),
    }, indent=1, ensure_ascii=False) + "\n")
    print(f"{out}: {len(synsets)} synsets under {root}")
