# research-etl-kit — ingestion toolkit

Turns the resources in [`resources/manifest.csv`](resources/manifest.csv) into normalized,
LLM-ready Markdown + JSON. Downstream processing (chunking, embedding, analysis) builds on
`data/processed/`.

## Setup

```bash
uv sync                      # core: pandoc (bundled), PyMuPDF, trafilatura
uv sync --extra docling      # optional: Docling PDF extractor (CPU ok, slow first run)
uv sync --extra marker       # optional: Marker PDF extractor (GPU recommended)
```

Optional GROBID (structured references from PDFs):

```bash
docker run --rm -p 8070:8070 grobid/grobid:0.8.1
export RESEARCH_ETL_KIT_GROBID_URL=http://localhost:8070
```

## Usage

```bash
uv run research-etl-kit fetch                    # download everything (or: fetch <id> ..., --thread 03-mech-interp)
uv run research-etl-kit extract                  # run every available extractor, pick a primary text
uv run research-etl-kit resolve                  # suggest arXiv versions for non-arXiv PDFs
uv run research-etl-kit status                   # per-resource progress
uv run pytest
```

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
| 1 | `latex-pandoc` | arXiv LaTeX source | exact math, citations as `[@key]`, refs from `.bbl` |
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

- LaTeX that pandoc can't parse falls back to arXiv HTML. `latex.SANITIZE` rewrites common
  offenders such as LyX's `\global\long\def`. Add new patterns there.
- Figures are not extracted. Diagram-heavy papers (DisCoCirc) keep only captions and any raw
  TikZ/diagram macros.
- `nature.com` redirects automated clients to a sign-in host, so fetch the Nature paper by hand
  or use its PubMed Central copy.
- Semantic Scholar's unauthenticated API is rate-limited. `resolve` backs off and retries.
