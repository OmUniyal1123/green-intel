"""
Render the research manuscript for the web.

The manuscript lives outside the application tree, at ../research-paper/, and
stays the single source of truth: this module reads it, it never holds a copy.
Editing the Markdown and reloading the page is the whole publishing workflow.

Two details drive the implementation:

1. Markdown eats mathematics. A span like ``$n_{\\mathrm{train}}$`` contains
   underscores, which the emphasis rule rewrites into ``<em>`` tags, silently
   corrupting every equation on the page. Math spans are therefore stashed
   before conversion and restored afterwards, so MathJax receives them intact.

2. The figures are not in ``static/``. They are build outputs of
   ``make_figures.py``, so they are served through an explicit allow-list
   rather than by joining a request path onto a directory - which is how
   directory traversal gets shipped.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# Only these filenames are ever served from the paper directory. A request for
# anything else is a 404, whatever it looks like.
ALLOWED_FIGURES = {
    "fig1_leaderboard.png": "Fig. 1 — Test RMSE and R² against the analytic floor and ceiling.",
    "fig2_ablation.png": "Fig. 2 — Modality ablation; every fusion delta is negative.",
    "fig3_attribution.png": "Fig. 3 — Learned attribution against the analytic variance shares.",
    "fig4_diagnostics.png": "Fig. 4 — Ridge diagnostics; residuals match the injected noise.",
}

ALLOWED_DOWNLOADS = {
    "manuscript.md": ("manuscript.md", "text/markdown", "Manuscript (Markdown)"),
    "manuscript.tex": ("manuscript.tex", "application/x-tex", "Manuscript (IEEE LaTeX)"),
    "metrics.json": ("results/metrics.json", "application/json", "Results (JSON)"),
    "raw_runs.csv": ("results/raw_runs.csv", "text/csv", "Per-seed raw runs (CSV)"),
    "experiment.py": ("experiment.py", "text/x-python", "Experiment source"),
}

# Inline and display math, protected from the Markdown emphasis rules.
_MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$", re.S)


@dataclass(frozen=True)
class Paper:
    html: str
    toc: list[dict]
    title: str
    word_count: int
    sha256: str
    figures: list[dict]
    downloads: list[dict]
    available: bool = True
    error: str | None = None


def _empty(error: str) -> Paper:
    return Paper(html="", toc=[], title="Research paper", word_count=0,
                 sha256="", figures=[], downloads=[], available=False, error=error)


def _protect_math(text: str) -> tuple[str, list[str]]:
    spans: list[str] = []

    def stash(m: re.Match) -> str:
        spans.append(m.group(0))
        # A token Markdown will not touch: no underscores, no asterisks.
        return f"MATHSPAN{len(spans) - 1}ENDMATH"

    return _MATH.sub(stash, text), spans


def _restore_math(html: str, spans: list[str]) -> str:
    for i, span in enumerate(spans):
        html = html.replace(f"MATHSPAN{i}ENDMATH", span)
    return html


def _slug(text: str) -> str:
    s = re.sub(r"[^\w\s-]", "", text.lower()).strip()
    return re.sub(r"[\s_]+", "-", s)


def _build_toc(markdown_text: str) -> tuple[list[dict], dict[str, str]]:
    """
    Collect level-2 headings for the sidebar.

    Built from the source rather than by re-parsing the generated HTML, so the
    anchor ids are chosen here and injected deterministically.
    """
    toc, anchors = [], {}
    for line in markdown_text.split("\n"):
        if line.startswith("## "):
            heading = line[3:].strip()
            anchor = _slug(heading)
            anchors[heading] = anchor
            number, _, label = heading.partition(". ")
            toc.append({
                "anchor": anchor,
                "number": number if number.isdigit() else "",
                "label": label or heading,
                "full": heading,
            })
    return toc, anchors


def load_paper(paper_dir: Path) -> Paper:
    """Read, convert and cache the manuscript. Never raises."""
    source = paper_dir / "manuscript.md"
    if not source.is_file():
        return _empty(f"manuscript.md not found at {source}")

    try:
        import markdown as md_lib
    except ImportError:
        return _empty("the 'markdown' package is not installed")

    try:
        raw = source.read_text(encoding="utf-8")
    except OSError as exc:
        return _empty(f"could not read manuscript.md: {exc}")

    toc, anchors = _build_toc(raw)

    # Drop the H1: the page supplies its own masthead, and two titles read badly.
    body = re.sub(r"^#\s+.*?\n", "", raw, count=1)

    # Give each H2 a stable id so the sidebar can link to it.
    def anchor_heading(m: re.Match) -> str:
        heading = m.group(1).strip()
        return f'## {heading} {{: #{anchors.get(heading, _slug(heading))} }}'

    body = re.sub(r"^##\s+(.+)$", anchor_heading, body, flags=re.M)

    protected, spans = _protect_math(body)

    html = md_lib.markdown(
        protected,
        extensions=["tables", "fenced_code", "attr_list", "sane_lists", "md_in_html"],
        output_format="html5",
    )
    html = _restore_math(html, spans)

    # The manuscript is a repository-controlled document, not user input, so it
    # is trusted in the same way a template is. Sanitising anyway costs nothing
    # and means a pasted-in external document cannot inject script.
    try:
        import bleach

        allowed_tags = set(bleach.sanitizer.ALLOWED_TAGS) | {
            "p", "h2", "h3", "h4", "pre", "code", "hr", "br", "img", "figure",
            "figcaption", "table", "thead", "tbody", "tr", "th", "td", "span",
            "div", "sub", "sup", "em", "strong", "blockquote", "ul", "ol", "li", "a",
        }
        html = bleach.clean(
            html, tags=allowed_tags,
            attributes={"a": ["href", "title"], "img": ["src", "alt"],
                        "*": ["id", "class"]},
            strip=False,
        )
    except ImportError:
        log.info("bleach not installed; serving manuscript HTML unsanitised")

    figures = [
        {"file": name, "caption": caption}
        for name, caption in ALLOWED_FIGURES.items()
        if (paper_dir / "figures" / name).is_file()
    ]
    downloads = [
        {"key": key, "label": label, "bytes": (paper_dir / rel).stat().st_size}
        for key, (rel, _mime, label) in ALLOWED_DOWNLOADS.items()
        if (paper_dir / rel).is_file()
    ]

    title = next((ln[2:].strip() for ln in raw.split("\n") if ln.startswith("# ")),
                 "Research paper")

    return Paper(
        html=html,
        toc=toc,
        title=title,
        word_count=len(raw.split()),
        sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12],
        figures=figures,
        downloads=downloads,
    )


_cache: dict[str, Paper] = {}
_cache_key: dict[str, float] = {}


def get_paper(paper_dir: Path, reload_if_changed: bool = True) -> Paper:
    """
    Cached accessor.

    Keyed on the manuscript's mtime, so editing the Markdown and refreshing the
    browser shows the change without restarting the server, while a normal
    request does not re-parse 39 KB of Markdown.
    """
    key = str(paper_dir)
    source = paper_dir / "manuscript.md"
    try:
        mtime = source.stat().st_mtime
    except OSError:
        mtime = 0.0

    if not reload_if_changed and key in _cache:
        return _cache[key]
    if _cache_key.get(key) == mtime and key in _cache:
        return _cache[key]

    paper = load_paper(paper_dir)
    _cache[key] = paper
    _cache_key[key] = mtime
    if paper.available:
        log.info("manuscript loaded: %d words, %d sections, sha %s",
                 paper.word_count, len(paper.toc), paper.sha256)
    else:
        log.warning("manuscript unavailable: %s", paper.error)
    return paper
