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

## Phase 2: human-label expansion and controlled model comparison

Use notebooks 5 and 6 as the larger, pre-specified experiment (the smaller notebook 4 remains available as a pilot). Both notebooks expect the **private** notebook 2/3 artifacts in the same Drive folder, and clone the `v2/foundation` branch on a fresh Colab runtime.

1. Open [notebook 5 in Colab](https://colab.research.google.com/github/siddhilakkarsu-max/HeatHome/blob/v2/foundation/notebooks/HeatHome_5_phase2_label_collection.ipynb), mount Drive, and run the setup and labeler. It creates a locked, reproducible 500-image target manifest: 160 training, 80 development, 100 calibration and 160 test. All parks are assigned before labels are collected. If a role has fewer eligible images, its actual count is lower.
2. Label all images without seeing previous labels, AI predictions, location metadata or split roles. Use **Unclear** instead of guessing. The UI saves every answer and resumes from the same manifest. A second rater can independently review using a different pseudonym. Ratings, manifest, checksums and park assignment stay in Drive.
3. Open [notebook 6 in Colab](https://colab.research.google.com/github/siddhilakkarsu-max/HeatHome/blob/v2/foundation/notebooks/HeatHome_6_phase2_model_benchmark.ipynb), choose a GPU, set the same rater pseudonym, and run it. The candidate models are RGB ResNet-18, RGB+NIR ResNet-18, and RGB EfficientNet-B0. Same center crop, 12 epochs and seed for all, class-weighted loss, no brightness augmentation. The classical brightness baseline is fit only on training data.
4. Choose the neural model on development parks using the predeclared mean of dark-roof recall and macro F1. Keep it frozen. Estimate the conformal threshold on calibration parks and compare selected model against the brightness baseline on test parks once. Report class support, confusion matrices, review rate, dark-roof errors and descriptive park-bootstrap intervals.
5. Share only the reviewed aggregate `phase2_aggregate.json` for the updated research report. Keep individual labels, crops, identifiers, checkpoints and the assignments private. Do not reroll splits or change architecture after inspecting test results.

The benchmark stops if any role has fewer than five usable examples of a class, rather than silently publishing misleading metrics. This is a minimum guard, not a sufficient sample-size justification. Unclear exclusions may bias the evaluated sample. The actual study remains single-county; independent Pima and Harris labels are the next separate experiment. No neural network has been trained on new data in this code-only milestone.

A second reviewer can produce a paired agreement audit using the Phase 1 audit helper: rename `label_token` to `osm_id` and `rater` to `labeler` in copies of the two private ratings frames, concatenate, then call `v2.label_audit.audit` with the two pseudonyms. Do not export the joined data.

## Phase 2 automatic pilot and Phase 3 experimental ranking

**Existing labels only:** run `python -m v2.cpu_pilot /private/path/to/heathome_output` for a quick CPU benchmark on the existing Claude labels. It uses centered RGB+NIR crop features with logistic regression, extra trees, and histogram gradient boosting; parks are held apart for training, development, calibration and test. This is a lightweight *AI-label agreement pilot*, not human-verified accuracy or the final neural benchmark. [Notebook 7](https://colab.research.google.com/github/siddhilakkarsu-max/HeatHome/blob/v2/foundation/notebooks/HeatHome_7_automatic_training_pilot.ipynb) is a GPU version using the three CNN candidates. Neither replaces notebook 6.

**External validation:** notebook 6 now saves the chosen architecture, weights, Maricopa calibration threshold and brightness cutoffs in a private `frozen_model.pt` checkpoint. [Notebook 8](https://colab.research.google.com/github/siddhilakkarsu-max/HeatHome/blob/v2/foundation/notebooks/HeatHome_8_external_county_validation.ipynb) locks a random external sample of up to 160 previously processed mapped homes per county, retrieves date-matched NAIP crops, provides a private blinded label UI, and evaluates this unchanged model. Missing imagery and unclear labels are counted, not silently replaced. Date matching does not guarantee recovery of the exact original tile; the original run did not save external item IDs. Do not choose or recalibrate the model based on these external tests.

**Environmental exposure:** [Notebook 9](https://colab.research.google.com/github/siddhilakkarsu-max/HeatHome/blob/v2/foundation/notebooks/HeatHome_9_exposure_sensitivity_and_indoor_validation.ipynb) compares six hypothetical weighting scenarios against fixed county references, explicitly flags missing data, uncertain/unknown roof predictions and unstable priority. It is not a learned climate model. County percentiles are relative to their reference and not comparable across counties. Scores cannot determine aid eligibility. It uses historical V3 probabilities as a preliminary sensitivity analysis; it does not substitute the new selected model until that experiment is run. The optional consented indoor validation compares predicted ranks to independent measured temperatures on complete cases, with descriptive park-level bootstrap intervals.

All material with household-level data, imagery, labels, model checkpoints and indoor measurements stays in private storage. Only reviewed aggregates should be shared. New experiments require actual research artifacts; synthetic tests verify software behavior but provide no empirical performance claim.

## Executed preliminary experiments

The project owner supplied the private V1 research files. The CPU pilot and all three CNN candidates were trained on real data using the locked protocol, as well as a separate exploratory human-only grouped CV and three-county weighting-sensitivity analysis. See [aggregate results](../results/v2/README.md) and attached JSON. The negative agreement and coverage findings are documented rather than concealed. `v2.cnn_pilot` also runs the CNN experiment on CPU; `v2.human_pilot` performs the fixed exploratory human-only CV. No checkpoints, imagery, home-level files, or label rows are committed.
