"""Locate and run pandoc.

Resolution order: $RESEARCH_ETL_KIT_PANDOC, the binary bundled by pypandoc-binary
(if it actually runs on this CPU: the macOS arm64 wheel has shipped an x86_64
binary), then `pandoc` on PATH. The version used is recorded with every output.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from pathlib import Path

MIN_VERSION = (3, 1)
HERE = Path(__file__).parent
FILTER = HERE / "pandoc_flatten.lua"
TEMPLATE = HERE / "pandoc_template.md"

# Pandoc Markdown keeps citations as [@key] and unknown LaTeX (e.g. diagram macros)
# as raw TeX. HTML/attribute noise is stripped; figures and divs are flattened by
# pandoc_flatten.lua so captions and environment contents survive.
TARGET = "markdown" + "".join(
    f"-{x}" for x in (
        "raw_html", "native_divs", "native_spans", "fenced_divs", "bracketed_spans",
        "header_attributes", "link_attributes", "inline_code_attributes",
        "fenced_code_attributes", "smart", "multiline_tables", "simple_tables",
    )
)  # grid_tables stays on: it is the fallback for tables pipe tables can't express.


def _version_of(path: str) -> tuple[int, ...] | None:
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.match(r"pandoc\S*\s+(\d+(?:\.\d+)*)", out)
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


@functools.cache
def binary() -> tuple[str, str]:
    """Return (path, version) of a working pandoc >= MIN_VERSION."""
    candidates = [os.environ.get("RESEARCH_ETL_KIT_PANDOC")]
    try:
        import pypandoc

        candidates.append(str(Path(pypandoc.__file__).parent / "files" / "pandoc"))
    except ImportError:
        pass
    candidates.append(shutil.which("pandoc"))
    tried = []
    for c in filter(None, candidates):
        v = _version_of(c)
        tried.append(f"{c}: {'not runnable' if v is None else '.'.join(map(str, v))}")
        if v and v >= MIN_VERSION:
            return c, ".".join(map(str, v))
    raise RuntimeError(
        f"No working pandoc >= {'.'.join(map(str, MIN_VERSION))}. Tried: {'; '.join(tried) or 'nothing'}. "
        "Install one (e.g. `brew install pandoc`) or set RESEARCH_ETL_KIT_PANDOC."
    )


def version() -> str:
    return binary()[1]


def convert(src: Path, fmt: str, cwd: Path, timeout: int = 180, standalone: bool = False,
            shift_headings: int = 0) -> str:
    """Run pandoc on a file; cwd matters for LaTeX \\input resolution.

    standalone=True renders title/abstract (which pandoc keeps as metadata) into the body.
    """
    cmd = [binary()[0], str(src), "-f", fmt, "-t", TARGET, "--wrap=none", f"--lua-filter={FILTER}"]
    if standalone:
        cmd += ["--standalone", f"--template={TEMPLATE}"]
    if shift_headings:
        cmd.append(f"--shift-heading-level-by={shift_headings}")
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"pandoc failed: {proc.stderr.strip()[:2000]}")
    return proc.stdout
