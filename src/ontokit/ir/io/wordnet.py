"""Import WordNet subtrees as `HierarchyNode` concepts with `is_a` relations (plan IR-7).

Source: Princeton WordNet 3.0 as packaged by NLTK, the version and naming
(`animal.n.01`) the corpus papers use (geometry-of-concepts-dissertation#37, #75;
lattice-representation#15). The download is pinned to one commit of `nltk/nltk_data` and
checked against a sha256; it lives under the git-ignored data directory.

Concept ids are opaque. The synset name is kept as a `wn30` alias, the lemmas as
human-verified labels. That WordNet names are labels, not identity, follows the plan's
representation-first principle (§2.1).

WordNet's noun hierarchy is a DAG, not a tree: a synset can have several hypernyms
(`dog.n.01` is both a canine and a domestic animal). Every hypernym edge whose two ends
are inside the imported subtree is kept. Note that hierarchical-concepts#30 evaluates
single-parent hierarchies only, so analyses that assume a tree must pick a parent
explicitly.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import warnings
import zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ...paths import wordnet_dir
from ..graph import ConceptGraph
from ..schema import Concept, ExternalId, HierarchyNodeType, Label, Relation, make_id

WORDNET_VERSION = "3.0"
NLTK_DATA_COMMIT = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
WORDNET_URL = (f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK_DATA_COMMIT}"
               "/packages/corpora/wordnet.zip")
WORDNET_SHA256 = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
SOURCE = f"wordnet-{WORDNET_VERSION}"
ALIAS_SCHEME = "wn30"


class WordNetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Synset:
    name: str                    # e.g. "dog.n.01"
    offset: int
    pos: str
    definition: str
    lemmas: tuple[str, ...]      # surface forms, underscores replaced by spaces
    hypernyms: tuple[str, ...]   # direct parents (synset names)
    hyponyms: tuple[str, ...]    # direct children


class SynsetSource(Protocol):
    def synset(self, name: str) -> Synset: ...


# -------------------------------------------------------------------- download


def default_root() -> Path:
    """`.../nltk_data/corpora/wordnet`: NLTK's own layout, which its reader requires
    (it re-opens the corpus by name through `nltk.data.path` during start-up)."""
    return (wordnet_dir() / f"{WORDNET_VERSION}-{NLTK_DATA_COMMIT[:12]}" / "nltk_data"
            / "corpora" / "wordnet")


def download(*, force: bool = False) -> Path:
    """Fetch the pinned WordNet archive, verify its sha256 and unpack it. Returns the
    directory holding `data.noun` etc. Does nothing if it is already there."""
    root = default_root()
    if (root / "data.noun").exists() and not force:
        return root
    base = root.parent
    base.mkdir(parents=True, exist_ok=True)
    archive = base / "wordnet.zip.part"
    request = urllib.request.Request(WORDNET_URL, headers={"User-Agent": "ontokit"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as out:
        for block in iter(lambda: response.read(1 << 20), b""):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != WORDNET_SHA256:
        archive.unlink()
        raise WordNetError(f"wordnet.zip sha256 {digest.hexdigest()} != pinned {WORDNET_SHA256}")
    if root.exists():
        shutil.rmtree(root)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            # The archive is checksummed, but still refuse anything outside wordnet/.
            parts = Path(info.filename).parts
            if info.filename.startswith("/") or ".." in parts or parts[:1] != ("wordnet",):
                raise WordNetError(f"unexpected archive member {info.filename!r}")
        zf.extractall(base)
    archive.unlink()
    return root


# --------------------------------------------------------------------- sources


class NltkWordNet:
    """Reads the pinned WordNet files with NLTK's reader (no `nltk.download`)."""

    def __init__(self, root: Path | None = None):
        root = root or default_root()
        if not (root / "data.noun").exists():
            raise WordNetError(f"WordNet {WORDNET_VERSION} not found at {root}. "
                               "Run `make wordnet` (or `ontokit wordnet download`).")
        import nltk.data
        from nltk.corpus.reader import WordNetCorpusReader

        # NLTK only opens corpora under an authorized data path (nltk.pathsec), and its
        # reader looks the corpus up again by name while starting. Put the pinned copy
        # first on the path for this process so that lookup cannot resolve to some other
        # WordNet in ~/nltk_data. Nothing is downloaded.
        root = root.resolve()
        if root.parts[-2:] != ("corpora", "wordnet"):
            raise WordNetError(f"{root} must end in corpora/wordnet (NLTK's layout)")
        nltk_data = str(root.parents[1])
        if nltk_data in nltk.data.path:
            nltk.data.path.remove(nltk_data)
        nltk.data.path.insert(0, nltk_data)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The multilingual functions")
            self._wn = WordNetCorpusReader(str(root), None)
        if self._wn.get_version() != WORDNET_VERSION:
            raise WordNetError(f"{root} holds WordNet {self._wn.get_version()}, expected {WORDNET_VERSION}")

    def synset(self, name: str) -> Synset:
        try:
            s = self._wn.synset(name)
        except Exception as exc:  # noqa: BLE001 - NLTK raises its own error types
            raise WordNetError(f"no synset {name!r} in WordNet {WORDNET_VERSION}") from exc
        return Synset(
            name=s.name(), offset=s.offset(), pos=s.pos(), definition=s.definition(),
            lemmas=tuple(lemma.replace("_", " ") for lemma in s.lemma_names()),
            hypernyms=tuple(sorted(h.name() for h in s.hypernyms())),
            hyponyms=tuple(sorted(h.name() for h in s.hyponyms())),
        )


class FixtureWordNet:
    """A WordNet extract stored as JSON (see `scripts/make_wordnet_fixture.py`)."""

    def __init__(self, path: Path):
        data = json.loads(Path(path).read_text())
        if data["wordnet_version"] != WORDNET_VERSION:
            raise WordNetError(f"fixture is WordNet {data['wordnet_version']}, expected {WORDNET_VERSION}")
        self.root = data["root"]
        self._synsets = {
            name: Synset(name=name, offset=s["offset"], pos=s["pos"], definition=s["definition"],
                         lemmas=tuple(s["lemmas"]), hypernyms=tuple(s["hypernyms"]),
                         hyponyms=tuple(s["hyponyms"]))
            for name, s in data["synsets"].items()
        }

    def synset(self, name: str) -> Synset:
        try:
            return self._synsets[name]
        except KeyError:
            raise WordNetError(f"no synset {name!r} in fixture") from None


# ---------------------------------------------------------------------- import


def collect_subtree(source: SynsetSource, root: str, max_depth: int | None = None) -> dict[str, Synset]:
    """All synsets reachable from `root` through hyponym edges, breadth first, down to
    `max_depth` edges below the root (None: no limit)."""
    out = {root: source.synset(root)}
    queue = deque([(root, 0)])
    while queue:
        name, depth = queue.popleft()
        if max_depth is not None and depth >= max_depth:
            continue
        for child in out[name].hyponyms:
            if child not in out:
                out[child] = source.synset(child)
                queue.append((child, depth + 1))
    return out


def concept_id(synset_name: str) -> str:
    return make_id("concept", SOURCE, synset_name)


def synset_dump(synsets: dict[str, Synset]) -> dict:
    """The JSON form of a subtree, used for fixtures."""
    return {name: {"offset": s.offset, "pos": s.pos, "definition": s.definition,
                   "lemmas": list(s.lemmas), "hypernyms": list(s.hypernyms),
                   "hyponyms": list(s.hyponyms)}
            for name, s in sorted(synsets.items())}


def import_subtree(source: SynsetSource, root: str, *, max_depth: int | None = None,
                   graph: ConceptGraph | None = None, graph_name: str | None = None) -> ConceptGraph:
    """Add the subtree under `root` to a graph (a new one unless `graph` is given).

    Each synset becomes a `HierarchyNode` concept; each hypernym edge inside the subtree
    becomes an `is_a` relation from child to parent. Importing is deterministic and
    idempotent: ids derive from the synset name.
    """
    synsets = collect_subtree(source, root, max_depth)
    if graph is None:
        default = "wn-" + root.replace(".", "-").replace("_", "-")
        graph = ConceptGraph(name=graph_name or default)
    for name, s in sorted(synsets.items()):
        graph.add(Concept(
            id=concept_id(name),
            type=HierarchyNodeType(),
            labels=[Label(text=lemma, lang="en", source=SOURCE, human_verified=True) for lemma in s.lemmas],
            definition=s.definition,
            aliases=[ExternalId(scheme=ALIAS_SCHEME, value=name)],
            source=SOURCE,
        ))
    for name, s in sorted(synsets.items()):
        for parent in s.hypernyms:
            if parent in synsets:
                graph.add(Relation(
                    id=make_id("relation", SOURCE, "is_a", name, parent),
                    kind="is_a", sources=[concept_id(name)], target=concept_id(parent), source=SOURCE,
                ))
    return graph


def lemmas_of(graph: ConceptGraph, cid: str) -> list[str]:
    """A concept's WordNet lemma labels."""
    return [label.text for label in graph.concepts[cid].labels if label.source == SOURCE]


def subtree_lemmas(graph: ConceptGraph, cid: str) -> list[str]:
    """Sorted, de-duplicated lemma labels of a concept and all its `is_a` descendants."""
    ids = {cid} | graph.descendants(cid)
    return sorted({lemma for i in ids for lemma in lemmas_of(graph, i)})
