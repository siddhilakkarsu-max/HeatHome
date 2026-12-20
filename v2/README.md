# HeatHome V2: foundation

**Status:** implementation and synthetic tests; no new experimental performance results yet.

## 1. Immediate validation

Notebook 3 evaluates roof models on held-out parks, but its conformal thresholds pool predictions from different fold models whose training sets overlap, and its final model was fitted on all labels. That is not the same as calibration of one fixed trained model on separate, untouched data. V2 adds a three-way park-disjoint experiment using independent human labels for calibration and test.

Run `notebooks/HeatHome_4_v2_independent_validation.ipynb` in Colab after notebooks 1–3 have produced `homes_scored_si.csv`, `labels.csv` and `crops4.npz` in your private Drive folder. Clone the updated repository to `/content/HeatHome` or upload it there. Set your exact human labeler name, then run the notebook. It stops if class support is inadequate. The seed is fixed; don't reroll it after inspecting results.

You can calculate the outstanding kappa before a training run:

```bash
python -m v2.label_audit /private/path/labels.csv --rater "Your exact human labeler name"
```

Report the number of paired labels, skipped/unclear labels, confusion matrix and kappa. Do not publish the labels themselves. For a larger study, preselect held-out parks and organize independent labeling across counties and brightness strata; keep test labels separate from training and do not tune against them.

## 2. Public dashboard

```bash
python dashboard/build.py
```

Open `dashboard/index.html` locally (no server required). View county profiles, select benchmark metrics, and inspect historical uncertainty and data limitations. The dashboard only embeds allowlisted aggregate fields from `results/results_v3.json`; raw identifiers, home crops, park names and case studies never enter the output.

## 3. Planned milestones

| Milestone | Evidence required |
|---|---|
| Independent roof-label validation | Human agreement, class counts, park-disjoint test metrics, comparison to brightness |
| Geographic generalization | Independent held-out county labels across different climates |
| Environmental exposure score V2 | Robustness to missing inputs, neighbor-distance sensitivity, comparison to independent indoor measurements |
| Outreach workflow | Feedback from a heat-response organization; consent and restricted access for home-level tools |
| Challenge deliverables | Reproducible notebooks, updated model card, report, demo, honest impact/limitations |

The public dashboard is not an outreach list or validated heat-danger predictor. The V2 code produces roof classification and prediction sets, not diagnoses or individual risk probabilities. A model trained in one county cannot assume coverage in another.

## Tests

```bash
pip install numpy pandas scikit-learn
python -m unittest discover -s tests -p 'test_v2*.py' -v
```

The original tests additionally require shapely, pyproj and pytest. Keep all private files under the ignored private output directory; never commit data or model artifacts containing household identifiers.
