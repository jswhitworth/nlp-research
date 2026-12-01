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


def test_expand_column_types():
    t = (r"\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}" "\n"
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}" "\n"
         r"\begin{tabular}{L{3cm}|C|p{2cm}}a\end{tabular}"
         r"\begin{tabularx}{\linewidth}{CL{1in}}b\end{tabularx}")
    out = latex.expand_column_types(t)
    assert "newcolumntype" not in out
    assert r"\begin{tabular}{p{3cm}|l|p{2cm}}" in out
    assert r"\begin{tabularx}{\linewidth}{lp{1in}}" in out


def test_strip_drawings_and_inline_code():
    out = latex.sanitize_text(
        r"a \begin{tikzpicture}\draw (0,0);\end{tikzpicture} b $\{\lstinline[mathescape]{+}\}$ \lstinline|x_1|"
    )
    assert "tikzpicture" not in out and "[figure drawing omitted]" in out
    assert r"\texttt{+}" in out and r"\texttt{x_1}" in out and "lstinline" not in out


def test_bib_references_keeps_only_cited(tmp_path):
    (tmp_path / "refs.bib").write_text(
        "@article{a1, author={Doe, Jane and Roe, R.}, title={{Cited} Paper}, year={2024},"
        " journal={arXiv preprint arXiv:2401.01234}}\n"
        "@misc{unused, title={Not cited}}\n"
    )
    refs = latex.bib_references(tmp_path, {"a1"})
    assert len(refs) == 1
    r = refs[0]
    assert r.title == "Cited Paper" and r.authors == ["Doe, Jane", "Roe, R."]
    assert r.year == "2024" and r.arxiv_id == "2401.01234"


def test_leaked_font_declarations_match():
    from research_etl_kit.extract.html import LEAKED_FONT_DECL

    assert LEAKED_FONT_DECL.fullmatch('mathx"30\nmathx"38')
    assert not LEAKED_FONT_DECL.fullmatch("A normal sentence.")


def _have_pandoc():
    from research_etl_kit.extract import _pandoc

    try:
        _pandoc.binary()
        return True
    except RuntimeError:
        return False


@pytest.mark.skipif(not _have_pandoc(), reason="no working pandoc")
def test_pandoc_keeps_title_abstract_captions_and_ack(tmp_path):
    from research_etl_kit.extract import _pandoc

    (tmp_path / "m.tex").write_text(r"""\documentclass{article}
\title{Two\\Lines}\begin{document}\maketitle
\begin{abstract}The abstract.\end{abstract}
\section{S}
\begin{figure}\begin{subfigure}{.3\textwidth}\includegraphics{a.pdf}\caption{Sub}\end{subfigure}
\caption{Main caption.}\end{figure}
\begin{ack}Thanks.\end{ack}
\end{document}""")
    md = _pandoc.convert(tmp_path / "m.tex", "latex", cwd=tmp_path, standalone=True, shift_headings=1)
    assert md.startswith("# Two Lines\n")
    assert "## Abstract" in md and "The abstract." in md
    assert "## S" in md
    assert "**Figure:** Main caption." in md and "**Figure:** Sub" in md
    assert "Acknowledgments" in md and "Thanks." in md


def test_find_main_prefers_document_body(tmp_path):
    (tmp_path / "preamble.tex").write_text(r"\documentclass{article}")
    (tmp_path / "paper.tex").write_text(r"\input{preamble}\begin{document}x\end{document}")
    assert latex.find_main(tmp_path).name == "paper.tex"


def test_fix_input_extensions(tmp_path):
    (tmp_path / "sections").mkdir()
    (tmp_path / "sections" / "1.abstract.tex").write_text("x")
    out = latex.fix_input_extensions(r"\input{sections/1.abstract}\input{missing}", [tmp_path])
    assert out == r"\input{sections/1.abstract.tex}\input{missing}"


def test_drop_style_redefinitions_keeps_lookalikes():
    t = (r"\def\section{\@startsection{section}{1}{\z@}{-2ex}{1ex}{\bf}}"
         r"\def\sectionmark#1{keep}"
         r"\renewenvironment{abstract}{\begin{quote}}{\end{quote}}"
         r"\newenvironment{mine}{a}{b}")
    assert latex.drop_style_redefinitions(t) == r"\def\sectionmark#1{keep}\newenvironment{mine}{a}{b}"


def test_drop_template_packages_only_local_venue_styles(tmp_path):
    (tmp_path / "iclr2026_conference.sty").write_text("x")
    out = latex.drop_template_packages(
        r"\usepackage{iclr2026_conference,times}\usepackage{neurips_2025}\usepackage{amsmath}", [tmp_path])
    assert out == r"\usepackage{times}\usepackage{neurips_2025}\usepackage{amsmath}"


def test_strip_comments():
    src = "50\\% b % note\n   c\\includegraphics[%\n  width=1]{x}\n\\begin{verbatim}\n% keep\n\\end{verbatim}\nd \\\\% t\ne"
    assert latex.strip_comments(src) == (
        "50\\% b c\\includegraphics[width=1]{x}\n\\begin{verbatim}\n% keep\n\\end{verbatim}\nd \\\\e")


def test_register_assignments_removed_but_math_kept():
    out = latex.sanitize_text(r"\global\hyphenpenalty=1000 \parskip=2pt plus 1pt $\Delta=0.5$ $\lambda=0.1$")
    assert "hyphenpenalty" not in out and "parskip" not in out
    assert r"$\Delta=0.5$" in out and r"$\lambda=0.1$" in out


def test_tikzfig_and_color_env():
    out = latex.sanitize_text(
        r"a \[ \scalebox{0.8}{\tikzfig{x}} \] b \[ x^2 \] \ctikzfig{y} \def\bR{\begin{color}{red}}\def\e{\end{color}}")
    assert out.count("[figure drawing omitted]") == 2
    assert r"\[ x^2 \]" in out and "color}" not in out


def test_doctor_offline_runs():
    from typer.testing import CliRunner

    from research_etl_kit.cli import app

    result = CliRunner().invoke(app, ["doctor", "--offline"])
    assert "pandoc" in result.output and "network: skipped" in result.output
    assert result.exit_code in (0, 1)


def _doc(doc_id, sections, thread="01-test"):
    text = "\n\n".join(t for _, _, t in sections)
    return {
        "id": doc_id, "title": f"Title {doc_id}", "authors": ["A. Author"], "thread": thread,
        "venue_year": "2026", "source_type": "arxiv", "source_url": f"https://arxiv.org/abs/{doc_id}",
        "input_format": "latex", "extractor": "latex-pandoc", "extractor_version": "test",
        "markdown": text, "sections": [{"heading": h, "level": l, "text": t} for h, l, t in sections],
        "references": [], "content_sha256": "", "raw_sha256": "",
        "quality": {"chars": len(text), "words": len(text.split()), "sections": len(sections),
                    "math_spans": 0, "garbled_ratio": 0.0, "flags": []},
    }


def test_search_index(tmp_path):
    import json

    from research_etl_kit import search as s

    processed = tmp_path / "processed"
    (processed / "lrh").mkdir(parents=True)  # per-extractor subfolders must be ignored
    long_text = "\n\n".join(f"Paragraph {i} " + "filler " * 120 for i in range(5)) + "\n\nThe causal inner product appears here."
    docs = [
        _doc("lrh", [("Title lrh", 1, ""), ("Introduction", 2, "Concepts are directions."),
                     ("**Causal** inner product", 3, long_text)]),
        _doc("tom", [("Title tom", 1, ""), ("Probing", 2, "Theory of mind and belief probes.")], thread="04-tom"),
    ]
    for d in docs:
        (processed / f"{d['id']}.json").write_text(json.dumps(d))
    (processed / "lrh" / "pymupdf4llm.json").write_text(json.dumps(_doc("dup", [("x", 1, "causal")])))

    db = tmp_path / "index.db"
    stats = s.build(processed, db, processed / "INDEX.md")
    assert stats["documents"] == 2 and stats["passages"] > stats["sections"] - 2  # long section split

    con = s.connect(db, rebuild_if_stale=False)
    hits = s.search("causal inner product", con=con)
    assert [h.ref for h in hits] == ["lrh#2"]  # one hit per section despite several passages
    assert hits[0].heading == "Introduction > Causal inner product"  # path, emphasis removed
    assert s.search("chain-of-thought", con=con) == []  # hyphenated term is safe FTS syntax
    assert s.search('"belief probes" nonexistentword', con=con)[0].doc_id == "tom"  # falls back to any
    assert s.search("probing", thread="01-test", con=con) == []
    sec = s.get_section(*s.parse_ref("lrh#1"), con=con)
    assert sec["text"] == "Concepts are directions." and sec["of_sections"] == 3
    assert [d["id"] for d in s.list_documents(con=con)] == ["lrh", "tom"]
    assert "### `lrh`: Title lrh" in (processed / "INDEX.md").read_text()
    with pytest.raises(ValueError):
        s.parse_ref("lrh")


def test_fts_query_is_sanitized():
    from research_etl_kit.search import to_match

    assert to_match('LRH: "causal  inner" AND -x*') == '"LRH" AND "causal inner" AND "AND" AND "x"'
    assert to_match("chain-of-thought", "any") == '"chain of thought"'
    assert to_match("!!!") == ""
