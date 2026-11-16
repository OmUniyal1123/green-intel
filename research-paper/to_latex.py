"""
Convert manuscript.md to IEEEtran LaTeX.

Deliberately narrow: it handles the Markdown subset this manuscript uses
rather than attempting to be a general converter. Keeping the Markdown as the
single source and generating the .tex means the two cannot drift apart — the
alternative, maintaining both by hand, guarantees they will.

    python to_latex.py          -> manuscript.tex

Compile with pdflatex (IEEEtran.cls ships with TeX Live and Overleaf):
    pdflatex manuscript.tex && pdflatex manuscript.tex
"""

from __future__ import annotations

import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = BASE / "manuscript.md"
OUT = BASE / "manuscript.tex"

PREAMBLE = r"""%% Generated from manuscript.md by to_latex.py -- edit the Markdown, not this file.
\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts

\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{algorithmic}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{array}
\usepackage{url}
\usepackage[hidelinks]{hyperref}

\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}

\begin{document}

\title{%(title)s}

\author{\IEEEauthorblockN{[Author Name]}
\IEEEauthorblockA{\textit{Department of Computer Science and Engineering} \\
\textit{Graphic Era (Deemed to be University)}\\
Dehradun, Uttarakhand, India \\
[email]}
}

\maketitle

"""

FOOTER = r"""
\end{document}
"""


COMPOUND_MATH = [
    ("σ_ε", r"$\sigma_\varepsilon$"),
    ("ΔR²", r"$\Delta R^2$"),
    ("R²", r"$R^2$"),
    ("max_features", r"\texttt{max\_features}"),
    ("n_train", r"$n_{\mathrm{train}}$"),
    ("n_test", r"$n_{\mathrm{test}}$"),
]


def esc(text: str) -> str:
    """Escape LaTeX specials, leaving inline math and code spans alone."""
    # Protect inline math first.
    math = []

    def stash_math(m):
        math.append(m.group(0))
        return f"\x00MATH{len(math) - 1}\x00"
    text = re.sub(r"\$[^$]+\$", stash_math, text)

    # Compound symbol tokens are stashed as math too. Doing this after the
    # escaping loop below would be too late: the underscore in a token like
    # "sigma_epsilon" has already become "\_" by then and no longer matches.
    for _a, _b in COMPOUND_MATH:
        while _a in text:
            math.append(_b)
            text = text.replace(_a, "\x00MATH%d\x00" % (len(math) - 1), 1)

    code = []

    def stash_code(m):
        code.append(m.group(1))
        return f"\x00CODE{len(code) - 1}\x00"
    text = re.sub(r"`([^`]+)`", stash_code, text)

    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")]:
        text = text.replace(a, b)

    # Compound tokens first: handled after the generic map they would be
    # split across separate math groups.
    for a, b in [("σ_ε", r"$\sigma_\varepsilon$"),
                 ("R²", r"$R^2$"),
                 ("ΔR²", r"$\Delta R^2$")]:
        text = text.replace(a, b)

    # Typography that LaTeX wants spelled out.
    repl = {
        "±": r"$\pm$", "×": r"$\times$", "—": "---", "–": "--",
        "≈": r"$\approx$", "≤": r"$\leq$", "≥": r"$\geq$", "→": r"$\rightarrow$",
        "σ": r"$\sigma$", "ε": r"$\varepsilon$", "α": r"$\alpha$", "Δ": r"$\Delta$",
        "𝒰": r"$\mathcal{U}$", "𝒩": r"$\mathcal{N}$", "²": r"$^2$",
        "°": r"$^\circ$", "“": "``", "”": "''", "‘": "`", "’": "'",
        "−": r"$-$", "…": r"\ldots{}", "·": r"$\cdot$", "<": r"$<$", ">": r"$>$",
    }
    for a, b in repl.items():
        text = text.replace(a, b)

    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"\\textit{\1}", text)
    text = re.sub(r"\[(\d+)\]", r"\\cite{ref\1}", text)

    for i, c in enumerate(code):
        safe = c.replace("\\", r"\textbackslash{}").replace("_", r"\_") \
                .replace("&", r"\&").replace("%", r"\%").replace("#", r"\#") \
                .replace("{", r"\{").replace("}", r"\}")
        text = text.replace(f"\x00CODE{i}\x00", r"\texttt{" + safe + "}")
    for i, m in enumerate(math):
        text = text.replace(f"\x00MATH{i}\x00", m)
    return text


def convert_table(lines: list[str]) -> str:
    """Markdown pipe table -> booktabs tabular inside a table* float."""
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    header, body = rows[0], rows[2:]          # rows[1] is the alignment rule
    ncol = len(header)
    spec = "l" + "r" * (ncol - 1)

    out = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
           r"\begin{tabular}{" + spec + "}", r"\toprule",
           " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    for r_ in body:
        cells = (r_ + [""] * ncol)[:ncol]
        out.append(" & ".join(esc(c) for c in cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def convert(md: str) -> str:
    lines = md.split("\n")
    title = "Untitled"
    body: list[str] = []
    i = 0
    in_refs = False

    while i < len(lines):
        ln = lines[i]

        # title
        if ln.startswith("# ") and title == "Untitled":
            title = esc(ln[2:].strip())
            i += 1
            continue

        # horizontal rules and the YAML-ish front matter separators
        if ln.strip() in ("---", "***"):
            i += 1
            continue

        # headings
        if ln.startswith("### "):
            body.append(r"\subsection{" + esc(re.sub(r"^\d+\.\d+\s+", "", ln[4:].strip())) + "}")
            i += 1
            continue
        if ln.startswith("## "):
            head = ln[3:].strip()
            in_refs = head.lower().startswith("references")
            if in_refs:
                body.append(r"\begin{thebibliography}{00}")
            else:
                body.append(r"\section{" + esc(re.sub(r"^\d+\.?\s+", "", head)) + "}")
            i += 1
            continue

        # byline -- already rendered by the uthor block
        if ln.startswith("**Author(s):**") or ln.startswith("**Correspondence:**"):
            i += 1
            continue

        # abstract
        if ln.startswith("**Keywords:**"):
            body.append(r"\begin{IEEEkeywords}")
            body.append(esc(ln.replace("**Keywords:**", "").strip()))
            body.append(r"\end{IEEEkeywords}")
            i += 1
            continue

        # display math
        if ln.strip().startswith("$$"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("$$"):
                block.append(lines[i])
                i += 1
            i += 1
            body.append(r"\begin{equation}")
            body.append("\n".join(block).strip())
            body.append(r"\end{equation}")
            continue

        # tables
        if ln.strip().startswith("|") and i + 1 < len(lines) and set(lines[i + 1].strip()) <= set("|-: "):
            tbl = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i])
                i += 1
            body.append(convert_table(tbl))
            continue

        # references
        if in_refs and re.match(r"^\[\d+\]", ln.strip()):
            m = re.match(r"^\[(\d+)\]\s*(.+)$", ln.strip())
            body.append(r"\bibitem{ref" + m.group(1) + "} " + esc(m.group(2)))
            i += 1
            continue

        # block quote
        if ln.strip().startswith(">"):
            quote = []
            while i < len(lines) and (lines[i].strip().startswith(">") or not lines[i].strip()):
                if lines[i].strip().startswith(">"):
                    quote.append(lines[i].strip().lstrip("> ").rstrip())
                    i += 1
                else:
                    break
            body += [r"\begin{quote}", esc(" ".join(quote)), r"\end{quote}"]
            continue

        # lists
        if re.match(r"^\s*(\d+\.|[-*])\s+", ln):
            ordered = bool(re.match(r"^\s*\d+\.", ln))
            env = "enumerate" if ordered else "itemize"
            body.append(r"\begin{" + env + "}")
            while i < len(lines) and re.match(r"^\s*(\d+\.|[-*])\s+", lines[i]):
                item = re.sub(r"^\s*(\d+\.|[-*])\s+", "", lines[i])
                body.append(r"\item " + esc(item))
                i += 1
            body.append(r"\end{" + env + "}")
            continue

        # plain paragraph
        if ln.strip():
            body.append(esc(ln.strip()))
        else:
            body.append("")
        i += 1

    if in_refs:
        body.append(r"\end{thebibliography}")

    tex = PREAMBLE % {"title": title}

    # The abstract is everything between the Abstract heading and Keywords.
    joined = "\n".join(body)
    joined = joined.replace(r"\section{Abstract}", r"\begin{abstract}", 1)
    joined = joined.replace(r"\begin{IEEEkeywords}",
                            "\\end{abstract}\n\n\\begin{IEEEkeywords}", 1)

    tex += joined + FOOTER
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    return tex


def main() -> int:
    md = SRC.read_text(encoding="utf-8")
    tex = convert(md)
    OUT.write_text(tex, encoding="utf-8")

    checks = {
        r"\documentclass[conference]{IEEEtran}": r"\documentclass[conference]{IEEEtran}" in tex,
        r"\begin{abstract}": r"\begin{abstract}" in tex,
        r"\end{abstract}": r"\end{abstract}" in tex,
        r"\begin{IEEEkeywords}": r"\begin{IEEEkeywords}" in tex,
        r"\begin{thebibliography}": r"\begin{thebibliography}" in tex,
        r"\end{document}": r"\end{document}" in tex,
    }
    print(f"wrote {OUT}  ({len(tex) // 1024} KB, {tex.count(chr(10))} lines)")
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'MISS'} {k}")
    print(f"  sections:  {tex.count(chr(92) + 'section{')}")
    print(f"  tables:    {tex.count(chr(92) + 'begin{table}')}")
    print(f"  equations: {tex.count(chr(92) + 'begin{equation}')}")
    print(f"  bibitems:  {tex.count(chr(92) + 'bibitem')}")
    unbal = tex.count(r"\begin{") - tex.count(r"\end{")
    print(f"  begin/end balance: {unbal} ({'balanced' if unbal == 0 else 'UNBALANCED'})")
    return 0 if all(checks.values()) and unbal == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
