# Climate Intelligence — Multi-Modal ML Benchmark

A benchmark harness for multi-modal regression: tabular meteorological instrument
readings fused with TF-IDF vectors over a meteorological bulletin corpus,
evaluated across four regressors and seven Indian agro-climatic zones.

```
climate-intel/
├── benchmark.ipynb     # the pipeline: synthesis → fusion → CV → figures → export
├── index.html          # editorial dashboard, reads results.json
├── results.json        # benchmark export (the contract between the two)
├── assets/             # publication figures written by the notebook
└── requirements.txt
```

## Read this first

**Every observation in this project is synthetic.** No measured Indian station
data is used, and no number produced here describes real climate. Two further
points decide how the results should be read:

1. **The text modality leaks by construction.** Bulletins are generated from
   the same latent state that generates the rainfall target. A text-only model
   reaches R² ≈ 0.74 with no instrument readings at all — that is the template
   table being read back, not meteorological skill. The notebook's ablation
   section measures the leak rather than hiding it behind a fused headline, and
   the only defensible number is the **fused-minus-tabular** gain (+0.049 R² for
   the winning model).

2. **The prescribed ranges are extreme tails.** Summer maxima are pinned to
   45–50 °C and annual rainfall to 2000–3000 mm because the specification asked
   for those windows. Both constraints are enforced exactly, and neither is
   representative of Indian conditions, which span far wider and mostly milder
   distributions.

## Run it

```bash
pip install -r requirements.txt

# Execute the pipeline (~100 s on a laptop CPU).
jupyter lab benchmark.ipynb          # or:
jupyter nbconvert --to notebook --execute --inplace benchmark.ipynb
```

That writes `results.json` and five figures into `assets/`.

Then view the dashboard. Opening `index.html` directly works — it carries an
embedded snapshot of the last verified run — but `fetch()` is blocked on
`file://`, so to read a fresh `results.json` serve it over HTTP:

```bash
python -m http.server 8000
# http://127.0.0.1:8000
```

The footer tells you which source is in use: green for live `results.json`,
amber for the embedded snapshot.

## What the pipeline does

| Stage | Detail |
|---|---|
| Synthesis | 3,360 rows: 7 zones × 4 stations × 10 years × 12 months |
| Causal design | A latent synoptic intensity drives *both* rainfall and the instruments; features are never derived from the target |
| Text corpus | Fragment templates on coarse ordinal tiers, 22% generic filler |
| Fusion | `ColumnTransformer`: scaled numerics ∥ one-hot categoricals ∥ TF-IDF (250 features, 1–2-grams) |
| Models | Ridge, SVR (RBF), Random Forest, XGBoost |
| Protocol | 5-fold CV × 3 modality configurations = 12 runs, plus a `GroupKFold` control |
| Metrics | RMSE, MAE, R² — reported as mean ± SD across folds |

The TF-IDF vectoriser is fitted **inside** the pipeline, so it refits on each
training fold. Fitting the vocabulary on the full dataset first — the common
shortcut — leaks test-fold token statistics into training and inflates
everything downstream.

## Results (seed 20240501)

Fused features, 5-fold CV:

| Model | RMSE (mm) | MAE (mm) | R² |
|---|---|---|---|
| XGBoost | 57.76 ± 3.12 | 34.58 | **0.9424 ± 0.0030** |
| Random Forest | 58.22 ± 3.37 | 35.18 | 0.9415 ± 0.0044 |
| Ridge | 86.01 ± 3.43 | 58.69 | 0.8722 ± 0.0075 |
| SVR (RBF) | 98.59 ± 7.02 | 54.51 | 0.8324 ± 0.0129 |

Modality ablation (R²):

| Model | tabular | text | fused | gain |
|---|---|---|---|---|
| XGBoost | 0.8931 | 0.7362 | 0.9424 | +0.0493 |
| Random Forest | 0.9042 | 0.7294 | 0.9415 | +0.0373 |
| Ridge | 0.8416 | 0.6555 | 0.8722 | +0.0306 |
| SVR (RBF) | 0.8353 | 0.1392 | 0.8324 | −0.0029 |

`GroupKFold` over station-years moved the winner's R² by 0.0008. That is
reported as measured: within-station-year coupling is weak in *this* generator.
It is **not** a general claim that random splits are safe for spatiotemporal
data, where they usually are not.

## Reproducibility

`main()` accepts the dataframe rather than rebuilding it, and seeds a fresh
generator when none is passed. Rebuilding internally would consume the already
advanced module RNG, so a second run in the same kernel would silently disagree
with the first. Verified: two consecutive full executions produce byte-identical
leaderboards.

## Swapping in real data

Replace `synthesize_climate_frame()` with a loader returning the same columns;
everything downstream runs unchanged. At that point drop `TEXT_NOISE_RATE`,
source genuine bulletins, and expect every score here to fall substantially —
the text-only row in particular should collapse toward zero. If it does not,
look for the leak before celebrating.
