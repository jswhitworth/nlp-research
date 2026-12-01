from __future__ import annotations

import subprocess
from pathlib import Path

import pypandoc

PANDOC = pypandoc.get_pandoc_path()
# Pandoc Markdown keeps citations as [@key] and unknown LaTeX (e.g. diagram macros)
# as raw TeX, but we strip HTML/attribute noise so the output reads cleanly.
TARGET = "markdown" + "".join(
    f"-{x}" for x in (
        "raw_html", "native_divs", "native_spans", "fenced_divs", "bracketed_spans",
        "header_attributes", "link_attributes", "inline_code_attributes",
        "fenced_code_attributes", "smart", "grid_tables", "multiline_tables", "simple_tables",
    )
)


def version() -> str:
    return pypandoc.get_pandoc_version()


def convert(src: Path, fmt: str, cwd: Path, timeout: int = 180) -> str:
    """Run pandoc on a file; cwd matters for LaTeX \\input resolution."""
    proc = subprocess.run(
        [PANDOC, str(src), "-f", fmt, "-t", TARGET, "--wrap=none"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pandoc failed: {proc.stderr.strip()[:2000]}")
    return proc.stdout
