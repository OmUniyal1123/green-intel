"""
Catalogue of the exploratory charts shown on /analysis.

The gallery used to be built in the browser from a JavaScript array. That had
two faults: the filenames were duplicated between disk and script so they could
drift apart silently, and a single JavaScript error anywhere on the page left
the grid empty with no indication that 31 images were missing.

The catalogue now lives here, the page renders server-side, and anything found
in static/images/ that is not described below still appears -- under an
"Other" heading rather than being silently dropped.
"""

from __future__ import annotations

from pathlib import Path

# filename -> (title, category, caption)
CHART_META: dict[str, tuple[str, str, str]] = {
    # ---- soil chemistry -------------------------------------------------
    "Nitrogen (N) Distribution.png": (
        "Nitrogen distribution", "soil",
        "Applied nitrogen across the training set; the strongest single nutrient signal."),
    "Phosphorus (P) Distribution.png": (
        "Phosphorus distribution", "soil",
        "Phosphate availability, which in practice is strongly pH dependent."),
    "Potassium (K) Distribution.png": (
        "Potassium distribution", "soil",
        "Potash levels - the widest nutrient range in the data."),
    "pH Distribution.png": (
        "Soil pH distribution", "soil",
        "Acidic laterite soils through to alkaline arid soils above pH 8.5."),

    # ---- climate --------------------------------------------------------
    "Temperature Distribution.png": (
        "Temperature distribution", "weather",
        "Observed temperature range in the training data - narrower than Indian extremes."),
    "Humidity Distribution.png": (
        "Humidity distribution", "weather",
        "Relative humidity, bimodal between arid and coastal profiles."),
    "Rainfall Distribution Plot.png": (
        "Rainfall distribution", "weather",
        "Per-observation rainfall. Note this is not an annual total."),
    "Displot for Rainfall Levels.png": (
        "Rainfall density", "weather",
        "Kernel density view of the same rainfall column."),

    # ---- crops ----------------------------------------------------------
    "Count Plot of Crop Types.png": (
        "Class balance", "crop",
        "All 22 crops carry exactly 100 rows - a perfectly balanced benchmark."),
    "Violin Plot – Feature Distribution by Crop.png": (
        "Feature spread by crop", "crop",
        "Nitrogen distribution per crop; overlap here is what the model must separate."),
    "Swarm Plot – Detailed Data Spread.png": (
        "pH spread by crop", "crop",
        "Per-crop pH, showing how narrow each crop's viable band is."),

    # ---- model behaviour ------------------------------------------------
    "Feature Importance.png": (
        "Feature importance", "model",
        "Which of the seven measurements the ensemble splits on most."),
    "Correlation Heatmap.png": (
        "Correlation heatmap", "model",
        "Low correlation between inputs means each carries distinct signal."),
    "confusion matrix.png": (
        "Confusion matrix", "model",
        "Off-diagonal mass concentrates in a small number of crop pairs."),
    "Combined Boxplot for Feature Analysis.png": (
        "All features, one scale", "model",
        "Why distance-based models need scaling: the ranges differ by orders of magnitude."),
    "PAIR  PLOT.png": (
        "Pairwise relationships", "model",
        "Every feature against every other, coloured by crop."),

    # ---- production (regenerated, unit-consistent) ----------------------
    "AgriculturalProductionAnalysis(India Dataset).png": (
        "Top states by production", "production",
        "Tonnes only, cumulative over 24 crop years. Sugarcane is ~49% of raw tonnage."),
    "Year-wise Production Trend.png": (
        "Production by year", "production",
        "Annual totals, filtered to a single unit."),
    "Season-wise Production Analysis.png": (
        "Production by season", "production",
        "Kharif, rabi and summer shares of total tonnage."),
    "Yield Analysis (Productivity Insight).png": (
        "Area-weighted yield", "production",
        "Total production divided by total area per crop, not a mean of ratios."),
    "AreavsProductionRelationship.png": (
        "Area against production", "production",
        "Log-log axes: both variables span five orders of magnitude."),
    "Top Crops Distribution in India.png": (
        "Top crops nationally", "production",
        "Share of the top six crops only, not of national output."),
    "Crop Distribution in Uttar Pradesh.png": (
        "Uttar Pradesh crop mix", "production",
        "Sugarcane dominates UP's tonnage at roughly 69%."),
    "Crop Distribution in Uttarakhand.png": (
        "Uttarakhand crop mix", "production",
        "A hill-state profile, very different from the plains."),
    "Cluster Visualization.png": (
        "K-means clustering", "production",
        "k chosen by silhouette score on log-transformed features, not assumed."),
    "DBSCAN.png": (
        "DBSCAN with eps sweep", "production",
        "No stable cluster structure exists - the sweep is the evidence."),

    # ---- prices ---------------------------------------------------------
    "Commodity Price Trend Analysis.png": (
        "MSP trend by commodity", "price",
        "Minimum support price trajectories across twelve crop years."),
    "Latest MSP Comparison.png": (
        "Latest MSP comparison", "price",
        "Announced support prices for the most recent season."),
    "Crop Price Growth Analysis.png": (
        "Price growth by crop", "price",
        "Percentage change since 2013-14, nominal rupees."),
    "Price Stability Analysis.png": (
        "Most stable MSPs", "price",
        "Lowest variation across the series."),
    "Multi-Crop Price Comparison.png": (
        "Multi-crop comparison", "price",
        "Several commodities on one axis for direct comparison."),
    "Percentage Increase in Crop Prices.png": (
        "Percentage price increase", "price",
        "Relative growth, which ranks differently from absolute price."),
    "Low vs High Growth Crops.png": (
        "Low against high growth", "price",
        "The spread between the fastest and slowest growing support prices."),
    "Price Distribution Analysis.png": (
        "MSP distribution across years", "price",
        "Boxplot of support prices per year across all commodities."),
    "Highest Priced Crops (Latest Year.png": (
        "Highest priced crops", "price",
        "Commodities commanding the largest support price this season."),
}

CATEGORIES: list[tuple[str, str]] = [
    ("all", "All"),
    ("soil", "Soil"),
    ("weather", "Climate"),
    ("crop", "Crops"),
    ("model", "Model"),
    ("production", "Production"),
    ("price", "Prices"),
    ("other", "Other"),
]


def discover_charts(images_dir: Path) -> list[dict]:
    """
    Build the gallery from what is actually on disk.

    Driving this from the filesystem rather than a hardcoded list means a chart
    can never be referenced but absent (a broken image) or present but
    unreferenced (an invisible one). Files without an entry in CHART_META still
    appear, under "other", with a title derived from the filename.
    """
    if not images_dir.is_dir():
        return []

    charts = []
    for path in sorted(images_dir.glob("*.png")):
        name = path.name
        title, category, caption = CHART_META.get(
            name,
            (path.stem.replace("_", " ").strip(), "other", ""),
        )
        charts.append({
            "file": name,
            "title": title,
            "category": category,
            "caption": caption,
            "kb": round(path.stat().st_size / 1024),
        })

    # Preserve the category order above; unknown categories sort last.
    order = {key: i for i, (key, _label) in enumerate(CATEGORIES)}
    charts.sort(key=lambda c: (order.get(c["category"], 99), c["title"]))
    return charts


def category_counts(charts: list[dict]) -> dict[str, int]:
    counts = {"all": len(charts)}
    for c in charts:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    return counts
