# GREEN Intel

Crop recommendation from soil and climate readings, a multi-modal ML benchmark,
and a controlled study of when feature fusion actually helps.

Three related pieces of work live in this repository:

| Directory | What it is |
|---|---|
| [`Crop-Predictions-System-main/`](Crop-Predictions-System-main/) | The web application — crop recommendation, nine-model benchmark, batch scoring, MSP prices |
| [`climate-intel/`](climate-intel/) | A multi-modal climate benchmark: tabular telemetry fused with meteorological bulletin text |
| [`research-paper/`](research-paper/) | A controlled study with a known Bayes limit, written up as a conference paper |

---

## Quick start

```bash
cd Crop-Predictions-System-main
pip install -r requirements.txt
python app.py
```

`app.py` is the only command you need. It trains the model if the artifacts are
missing (~2 minutes, once), then serves the site at <http://127.0.0.1:5000>.

```bash
python app.py --train      # force a retrain
python app.py --quick      # fast training profile
python app.py --port 8080  # different port
```

---

## The web application

Seven soil and climate readings produce a crop recommendation, a calibrated
confidence, and — where the reading falls outside what the model was trained on
— an explicit warning that it is extrapolating rather than predicting.

| Page | Contents |
|---|---|
| `/` | System health, top models, navigation |
| `/predict` | The recommendation form, top-3 alternatives, feedback |
| `/climate` | Indian climate bounds against the model's training range |
| `/supervised` | Nine-model leaderboard, calibration, weakest classes |
| `/analysis` | Per-class F1, error budget, 35-chart gallery |
| `/research` | The full research paper |
| `/upload` | Batch CSV scoring |
| `/msp` | Minimum support price trends |
| `/admin` | Prediction log and observed accuracy (token-guarded) |

### Benchmark

Nine classifiers, 5×3 repeated stratified cross-validation, on the
2,200-row Crop Recommendation dataset (22 balanced classes):

| Model | Accuracy | Macro-F1 | Log loss |
|---|---|---|---|
| Random Forest | 99.50 ± 0.27 | 99.50 | 0.0520 |
| **CatBoost** | 99.42 ± 0.31 | 99.42 | **0.0274** |
| Extra Trees | 99.35 ± 0.27 | 99.35 | 0.0963 |
| XGBoost | 99.26 ± 0.45 | 99.25 | 0.0305 |
| Decision Tree | 98.80 ± 0.63 | 98.80 | 0.4314 |
| SVM (RBF) | 98.32 ± 0.51 | 98.31 | 0.1505 |
| KNN | 97.38 ± 0.58 | 97.37 | 0.1861 |
| Logistic Regression | 97.12 ± 0.54 | 97.10 | 0.2095 |
| Ridge Classifier | 87.59 ± 1.20 | 87.22 | 0.7236 |

CatBoost ranks second on accuracy but **first on log loss** — its confidence
values are far better calibrated, which matters more than rank when a person
reads the percentage.

Every figure on the site is read from `artifacts/metrics.json`, written by
`train.py`. Nothing is hardcoded: retrain and the site updates.

---

## What this project does not claim

A 99% benchmark is a statement about the dataset, not about a field.

- The training data is a **balanced, near-separable public benchmark**. High
  accuracy on it is easy and says little about real plots.
- **Two crops carry almost the entire error budget** — rice (F1 92.8) and jute
  (F1 93.2) — while every other class sits near 100. The headline average hides
  them, so `/analysis` shows them directly.
- The `rainfall` column spans **20–299 mm**, which is not an annual total.
  Indian annual rainfall genuinely reaches 3,000 mm, so `/climate` shows both
  ranges side by side and never conflates them.
- Readings outside the training range return
  `reliability: out_of_distribution` rather than a confident answer. A tree
  ensemble extrapolates by clamping to its nearest leaf, so it stays confident
  on inputs it has never seen — that flag is the only thing that says so.

---

## Research paper

`research-paper/` contains a controlled study of tabular–text feature fusion,
readable in the app at `/research`.

The headline finding is a negative one, and it is the point: the specified
target is exactly linear, so the Bayes limit is computable in closed form
(RMSE ≥ 1.500, R² ≤ 0.9602). Ridge reaches within 1.1 % of that floor, and
multi-modal fusion **degrades every one of five regressors**. A text-only model
still scores R² ≈ 0.78–0.83 — which looks impressive and is a lossy
re-description of three numbers.

```bash
cd research-paper
python experiment.py --seeds 5   # ~25 s, reproduces every number
```

All 86 quantitative claims in the manuscript are machine-checked against
`results/metrics.json`.

---

## Development

```bash
cd Crop-Predictions-System-main
pip install -r requirements-dev.txt
pytest -q          # 87 tests
ruff check .
```

CI runs lint, training, the test suite and a production-boot check on Python
3.11 and 3.12 — on Linux, deliberately, because a case-sensitive filesystem
catches a class of bug Windows hides.

### Production

```bash
gunicorn wsgi:app        # app.py is the development launcher
```

`APP_ENV=production` refuses to start without `SECRET_KEY` and `ADMIN_TOKEN`.
See [`.env.example`](Crop-Predictions-System-main/.env.example).

---

## Data sources

| File | Source |
|---|---|
| `Crop_recommendation.csv` | Public crop recommendation benchmark, 2,200 rows, 22 classes |
| `India Agriculture Crop Production.csv` | District-level production, 1997–2021 |
| `RS_Session_266_AU_121_B_i.csv` | Minimum support prices, 17 commodities, 2013–2025 |

Production is recorded in tonnes, bales **and** nuts. Summing those together
is meaningless, so every production chart filters to tonnes and states what it
excluded.

---

*Built as an academic project at Graphic Era (Deemed to be University), Dehradun.*
