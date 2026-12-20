# HeatHome V2 preliminary experimental results — December 19, 2026

These experiments use the actual privately stored V1 data, not synthetic inputs. Only aggregate results are published. Do not describe the pilots as human-verified roof accuracy or indoor heat-risk prediction.

## AI-label pilot: fixed park-disjoint split

294 usable Claude labels, split before training/model selection: 117 train (15 parks), 58 development (8 parks), 57 calibration (9 parks), 62 test (5 parks). The test includes seven dark roofs. Both pipelines use the same split and their selected model is chosen on development, according to the prespecified mean of dark recall and macro F1. The brightness baseline is learned on training only. Neural candidates were fine-tuned for 12 epochs with ImageNet initialization on CPU; all three completed. No tuning on these test scores.

| Selected model | Test accuracy | Macro F1 | Dark recall |
|---|---:|---:|---:|
| Brightness baseline | 69.4% | .562 | 14.3% (1/7) |
| Extra Trees (CPU) | 75.8% | .732 | 57.1% (4/7) |
| EfficientNet-B0 (CNN) | 67.7% | .680 | 71.4% (5/7) |

The CNN missed fewer AI-labeled dark roofs but was less accurate overall. Development results for the three CPU and three CNN candidates, confusion matrices, support, and park-bootstrap intervals appear in the JSON files. The five test parks and seven dark roofs are too few for precise performance estimates. The descriptive park-bootstrap dark recall intervals span 0–1 for both selected models.

Conformal target coverage was 90%, but held-out empirical coverage was 80.6% for Extra Trees and 72.6% for EfficientNet-B0. This shortfall matters: neither prediction set system is deployment-ready. CNN dark-in-set recall was 6/7; zero dark roofs were incorrectly auto-answered as singleton classes, but this is only seven cases and overall coverage was low. CPU dark-in-set recall was 4/7, with three incorrect dark singleton answers.

## Label-quality audit and human-only exploratory CV

60 paired human/Claude labels from 28 parks: 23/60 agree (38.3%), Cohen's kappa −0.060. All matched existing home IDs and there were no duplicate home/rater records. This does not prove which rater was right; verify class definitions, target crop and original answer-to-image ordering. Excluding every park containing one of the 60 human annotations leaves only 36 AI labels in nine parks, including one dark roof, so an AI-trained independent human-held-out benchmark would be inadequately supported.

As a separate exploratory analysis, train the same fixed Extra Trees model on human labels only with five-fold group CV by park (48 train, 12 held out in each fold). Pooled out-of-fold accuracy: 53.3% vs. 48.3% for the brightness baseline, macro F1 .420 vs .331, dark recall 1/5 vs 0/5. The majority-human-class frequency is 32/60 (53.3%), so this is not compelling evidence of a reliable human-label classifier. This small cross-validation is not the locked final study; the labels themselves require review.

## Historical V3 exposure sensitivity

| County | Homes | Balanced high (≥80th percentile) | High under all six scenarios | Any scenario changes high-status |
|---|---:|---:|---:|---:|
| Maricopa | 9,486 | 1,897 | 383 | 3,406 |
| Pima | 5,751 | 1,150 | 290 | 1,951 |
| Harris | 712 | 142 | 34 | 245 |
| Total | 15,949 | 3,189 | 707 | 5,602 |

All six scenarios are hypothetical. County-relative percentiles are calculated separately; these aggregate counts do not compare absolute heat across counties. The analysis examines rank sensitivity, not actual indoor heat severity; 707 of 3,189 balanced-high homes remained high under every scenario. Pima and Harris lack stored per-home model review flags, so their roof uncertainty is unknown and all require review. Maricopa has 4,306 review flags including uncertainty or unstable high status. No household list is published.

## Reproduce privately

- `python -m v2.cpu_pilot /private/path/to/heathome_output`
- `python -m v2.cnn_pilot /private/path/to/heathome_output --threads 4`
- `python -m v2.human_pilot /private/path/to/heathome_output --rater YOUR_PRIVATE_RATER_ID`
- Notebooks 5–6: collect a larger blinded human corpus and execute the independently reviewed benchmark.
- Notebook 9: exposure sensitivity and optional consented indoor pilot.

Critical next step: independently re-label/verify the 60 pairs, then expand human-labeled training/evaluation parks. Do not publish claims of deployment readiness or improve reported metrics by rerolling the existing held-out test.
