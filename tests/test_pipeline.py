import gzip
import io
import tarfile

import pytest

from research_etl_kit.extract import latex
from research_etl_kit.manifest import load
from research_etl_kit.normalize import garbled_ratio, quality, split_sections


def test_manifest_loads_with_unique_ids():
    entries = load()
    assert len(entries) == 39
    assert len({e.id for e in entries}) == len(entries)
    assert all(e.source_id for e in entries if e.source_type == "arxiv")


def test_split_sections():
    secs = split_sections("preamble\n# A\ntext a\n## B\ntext b\n")
    assert [(s.heading, s.level) for s in secs] == [("", 0), ("A", 1), ("B", 2)]
    assert secs[2].text == "text b"


def test_quality_flags_short_paper():
    q = quality("# x\nshort", split_sections("# x\nshort"), "arxiv")
    assert "short" in q.flags and "few-sections" in q.flags


def test_garbled_ratio():
    assert garbled_ratio("abc") == 0
    assert garbled_ratio("a�") == 0.5


def _targz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_unpack_and_find_main(tmp_path):
    eprint = tmp_path / "eprint.bin"
    eprint.write_bytes(_targz({
        "sec/intro.tex": b"intro",
        "main.tex": b"\\documentclass{article}\\begin{document}\\input{sec/intro}\\end{document}",
    }))
    src = tmp_path / "src"
    assert latex.unpack(eprint, src)
    assert latex.find_main(src).name == "main.tex"


def test_unpack_single_gzipped_tex(tmp_path):
    eprint = tmp_path / "eprint.bin"
    eprint.write_bytes(gzip.compress(b"\\documentclass{article}"))
    assert latex.unpack(eprint, tmp_path / "src")
    assert (tmp_path / "src" / "main.tex").exists()


def test_unpack_rejects_path_traversal(tmp_path):
    eprint = tmp_path / "eprint.bin"
    eprint.write_bytes(_targz({"../evil.tex": b"x"}))
    with pytest.raises(tarfile.TarError):
        latex.unpack(eprint, tmp_path / "src")
    assert not (tmp_path / "evil.tex").exists()


def test_sanitize_lyx_defs(tmp_path):
    (tmp_path / "a.tex").write_text(r"\global\long\def\floor#1{x}")
    latex.sanitize(tmp_path)
    assert (tmp_path / "a.tex").read_text() == r"\def\floor#1{x}"
