# Research paper — multi-modal WSI regression

A controlled study of tabular–text feature fusion for Weather Severity Index
regression, evaluated against an analytically derived Bayes limit.

```
research-paper/
├── manuscript.md       the paper (source of truth, ~5,900 words)
├── manuscript.tex      IEEEtran LaTeX, generated from the Markdown
├── to_latex.py         the converter
├── experiment.py       the experiment — reproduces every number
├── make_figures.py     publication figures
├── results/
│   ├── metrics.json    every reported figure, serialised
│   └── raw_runs.csv    per-seed, per-model, per-modality rows
└── figures/            fig1–fig4 as PNG and PDF
```

## Reproduce

```bash
python experiment.py --seeds 5     # ~25 s, writes results/
python make_figures.py             # writes figures/
python to_latex.py                 # regenerates manuscript.tex
```

Environment: Python 3.12, scikit-learn 1.8.0, XGBoost 2.1.2, CatBoost 1.2.10,
NumPy 1.26.4, pandas 3.0.2, SciPy 1.17.1. Seeds 42–46.

## What the paper actually argues

The specified WSI target expands to

```
WSI = 0.8·T + 0.15·H + 0.005·R + ε,    ε ~ N(0, 1.5²)
```

which is **exactly linear** in three of the four inputs. That single fact
determines the whole study:

- The Bayes limit is computable in closed form: **RMSE ≥ 1.500**, **R² ≤ 0.9602**.
- A reported R² of 0.96 is therefore the *ceiling*, not an achievement.
- Bulletins written from T/H/R are a lossy re-description of the tabular
  stream, so fusion **cannot** add information — and measurably costs accuracy.
- Wind speed is in the feature matrix but not in the target: a planted
  distractor that calibrates the attribution noise floor.

## Headline results

| Model | RMSE | R² | vs. floor |
|---|---|---|---|
| **Ridge** | **1.513 ± 0.021** | **0.9594 ± 0.0006** | **+1.1 %** |
| CatBoost | 1.573 ± 0.037 | 0.9561 ± 0.0019 | +4.9 % |
| SVR (RBF) | 1.666 ± 0.026 | 0.9508 ± 0.0012 | +11.1 % |
| XGBoost | 1.667 ± 0.045 | 0.9507 ± 0.0025 | +11.1 % |
| Random Forest | 1.711 ± 0.058 | 0.9481 ± 0.0033 | +14.1 % |
| *Oracle (floor)* | *1.496* | *0.9603* | *0 %* |

Fusion ΔR² is negative for all five models (−0.0003 to −0.0078), significant
for three under paired *t*-tests. Text-only reaches R² 0.78–0.83 — the mirage
the paper is about.

## Before you submit

1. **Add domain references.** Section 2.5 says so explicitly. The ten
   references in Section 8 are real, foundational and verifiable; there are
   deliberately **no** India-specific meteorology citations, because inventing
   plausible-looking ones is the fastest way to fail a review. Search IEEE
   Xplore / Springer Link / IMD reports and add 8–15.
2. **Fill in author name, affiliation and email** (`[Author Name]`, `[email]`
   in `manuscript.tex`).
3. **Insert the figures.** `manuscript.tex` references Fig. 1–4 in the text;
   add `\includegraphics` blocks pointing at `figures/*.pdf`.
4. **Verify every citation** against the original publication.
5. **Compile:** `pdflatex manuscript.tex` twice (IEEEtran ships with TeX Live
   and Overleaf). Neither pdflatex nor pandoc is installed locally, so the
   `.tex` has been checked structurally — balanced environments, no stray
   escapes — but not compiled.

## Verification

Every quantitative claim in `manuscript.md` was machine-checked against
`results/metrics.json`: **86/86 matched**, zero placeholders.
