# research-etl-kit — ingestion toolkit

Turns the resources in [`resources/manifest.csv`](resources/manifest.csv) into normalized,
LLM-ready Markdown + JSON. Downstream processing (chunking, embedding, analysis) builds on
`data/processed/`.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and **pandoc ≥ 3.1**:

```bash
brew install uv pandoc
make setup                   # uv sync, then `research-etl-kit doctor`
```

`make doctor` (or `uv run research-etl-kit doctor`) checks pandoc, the optional extractors,
that `data/` is writable and that arXiv is reachable, and says how to fix anything missing.

The toolkit uses `$RESEARCH_ETL_KIT_PANDOC` if set, then the binary bundled by
`pypandoc-binary` if it runs, then `pandoc` on `PATH`. On Apple Silicon without Rosetta the
bundled binary does not run (the arm64 wheel ships an x86_64 pandoc), hence the Homebrew
install. The version used is recorded in every output.

Optional extractors:

```bash
uv sync --extra docling      # Docling PDF extractor (CPU ok, slow first run)
uv sync --extra marker       # Marker PDF extractor (GPU recommended)
docker run --rm -p 8070:8070 grobid/grobid:0.8.1      # GROBID: structured references from PDFs
export RESEARCH_ETL_KIT_GROBID_URL=http://localhost:8070
```

## Usage

```bash
make all                                   # fetch + extract everything
make fetch ARGS="coconut lrh-geometry"     # selected ids; or ARGS="--thread 03-mech-interp"
make extract ARGS="--only latex-pandoc"
make resolve                               # suggest arXiv versions for non-arXiv PDFs
make status                                # per-resource progress
make test
```

Each target wraps `uv run research-etl-kit …`, which you can also call directly. The bare
`research-etl-kit` command is only on your `PATH` inside the project environment: either
`source .venv/bin/activate`, or use [direnv](https://direnv.net/) with the included `.envrc`
(`direnv allow` once).

## Searching the corpus

`extract` also builds a full-text index of the primary texts (`data/index.db`, SQLite FTS5
with BM25 ranking and stemming) and a corpus map, `data/processed/INDEX.md`, listing every
document with its numbered sections. `make index` rebuilds both; queries also rebuild the
index if processed documents are newer.

```bash
make search Q="causal inner product"                       # or: uv run research-etl-kit search …
uv run research-etl-kit search '"theory of mind" probing' --thread 04-intent-belief-tom -k 5
uv run research-etl-kit search "latent reasoning" --json   # machine-readable hits
uv run research-etl-kit outline coconut                    # numbered sections of one document
uv run research-etl-kit section lrh-geometry#5             # full text of one section
```

Results are whole sections, each identified as `<doc id>#<section number>`; cite those refs.
Every query term is required; if nothing matches, any term counts. Put exact phrases in
double quotes. Long sections are indexed as ~350-word passages and ranked by their best one.
Section numbers come from the current extraction, so they can change if a document is
re-extracted with a different extractor.

### For agents (MCP)

`.mcp.json` registers a `research` MCP server (`uv run research-etl-kit mcp`, stdio) with
four tools: `search`, `get_section` (by ref), `get_outline` and `list_documents`. Claude Code
offers it when you open the repo (approve it once); other MCP clients can use the same
command. Agents that only read files can start from `data/processed/INDEX.md`.

The search interface (`research_etl_kit/search.py`) is independent of how it is stored, so
an embedding index or another backend can be added behind the same four calls.

## Pipeline

```
manifest.csv ─► fetch ─► data/raw/<id>/        eprint.bin, arxiv.html, paper.pdf, page.html, fetch.json
                extract ─► data/interim/<id>/  unpacked LaTeX, cleaned HTML, GROBID TEI
                normalize ─► data/processed/<id>/<extractor>.{json,md}   every extractor's output
                             data/processed/<id>.{json,md}               the chosen primary
                reports ─► data/reports/       status.csv, compare.md, alternates.json
```

**Source preference** (first one that succeeds without quality flags becomes primary):

| priority | extractor | input | notes |
|---|---|---|---|
| 1 | `latex-pandoc` | arXiv LaTeX source | exact math, title/abstract, figure captions, citations as `[@key]`, refs from `.bbl` or cited `.bib` entries |
| 2 | `arxiv-html-pandoc` | arXiv HTML (LaTeXML) | MathML → `$…$`, refs from bibliography |
| 3–6 | `docling`, `marker`, `grobid`, `pymupdf4llm` | PDF | `pymupdf4llm` is the always-available baseline; it loses math |
| 7–8 | `web-pandoc`, `trafilatura` | web page | pandoc keeps article headings; trafilatura is the fallback |
| 9 | `markdown` | GitHub README | passthrough |

Each output is a `Document` (see `src/research_etl_kit/schema.py`) with metadata, full Markdown,
sections, references, quality metrics (`words`, `sections`, `math_spans`, `garbled_ratio`,
`flags`), extractor name/version and SHA-256 hashes of the raw input and the text.

## Conventions

- `data/` is git-ignored. Never commit downloaded papers; re-create them with `research-etl-kit fetch`.
- Every stage is idempotent: `fetch` skips files already present (`--force` to refetch);
  `extract` rewrites outputs, and `--only <extractor>` re-runs a single extractor.
- Requests are throttled (arXiv: 1 per 3 s) and use a generic User-Agent.
- Downloaded archives are untrusted: tarballs are unpacked with Python's `data` filter
  (no absolute paths, `..`, or links outside the target).
- `resolve` only suggests alternates. Confirm a match, then edit the manifest row
  (`source_type=arxiv`, `source_id=<id>`).
- Add an extractor: write `(raw_dir, work_dir) -> Extraction | None` in `src/research_etl_kit/extract/`,
  then register it in `registry()` and `PRIORITY`.

## Known limitations

- LaTeX that pandoc can't parse falls back to arXiv HTML, then PDF. Before conversion,
  `extract/latex.py` repairs known problems in the unpacked copy (never in `data/raw`):
  - **Main file:** the main file is the one with `\begin{document}`, even when
    `\documentclass` is in an `\input` preamble.
  - **Inputs:** dotted names such as `\input{sections/1.abstract}` get `.tex` added; pandoc
    otherwise skips them silently.
  - **Comments:** TeX comments are removed outside verbatim blocks (pandoc fails on `%` inside
    optional arguments).
  - **Venue templates:** local style files such as ICLR, NeurIPS and TMLR are not loaded. In
    other local `.sty`/`.cls` files, redefinitions of `\section` and of standard environments
    like `abstract` are dropped. These lose headings or make pandoc loop forever.
  - **Macros:** LyX's `\global\long\def` becomes `\def`. `\newcolumntype` columns become
    `p{…}`/`l`. `\lstinline` becomes `\texttt`. `color` environments are removed. Layout
    registers on an explicit list (`\hyphenpenalty=…`) are removed.
  - **Drawings:** TikZ, pgfplots and TikZiT drawings become `[figure drawing omitted]`, along
    with any display-math block that wrapped them.

  Add new patterns there, with a test. Never use a generic `\name=value` rule, because it
  deletes math like `$\lambda=0.1$`.
- Sources with real LaTeX errors (e.g. `\begin{lemma}` closed by `\end{proposition}` in
  `distilling-text-circuits`) are not repaired, so those papers use PDF text.
- Word counts are not comparable across extractors. arXiv HTML keeps the reference list in the
  body, and its MathML adds tokens. LaTeX output stores references separately.
- Figure images are not extracted; captions are kept as `**Figure:** …` paragraphs.
- `nature.com` redirects automated clients to a sign-in host, so fetch the Nature paper by hand
  or use its PubMed Central copy.
- Semantic Scholar's unauthenticated API is rate-limited. `resolve` backs off and retries.
