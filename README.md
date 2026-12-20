# HeatHome

HeatHome uses aerial images and SI (computer vision) to find the mobile homes most exposed to dangerous heat, so cooling programs can reach them first.

## Why it matters

Mobile and manufactured homes are about 5% of housing in Maricopa County, Arizona, but were linked to about one in four indoor heat-related deaths in 2025 (Maricopa County Department of Public Health). Researchers at Arizona State University found that mobile home residents there are six to eight times more likely to die from heat than people in other housing. Dark metal roofs, little shade and homes packed close together all make these homes hotter, and all of these can be seen from above.

Maps of where mobile home parks are already exist. What does not exist yet is a home-by-home check of how ready each mobile home is for extreme heat. HeatHome is built to do that.

## What it does

1. Finds mobile home parks and individual home outlines from OpenStreetMap.
2. Reads free USDA NAIP aerial images (about 60 cm per pixel) for each park.
3. Measures each home: roof brightness, how much of the roof is dark, green tree cover over and around the home, and distance to the nearest neighbor.
4. Adds summer surface temperature from Landsat satellites.
5. Combines these into a heat-risk score from 0 to 100 and draws a map.
6. Saves a small picture of each home so roofs can be hand-labeled and an image model can be trained and tested (notebook 2).
7. Compares three roof models, uses conformal prediction to send unsure homes to a person, tests how much the visit list depends on the score's design, checks results by park income, and runs in other counties (notebook 3). Summary numbers from the December 2026 run are in `results/results_v3.json`.

## How to run it

Open `notebooks/HeatHome_1_data_and_features.ipynb` in Google Colab and choose Runtime > Run all, then notebooks 2 and 3 in order (notebook 3 runs fastest on a T4 GPU). Nothing needs to be installed on your computer. The images come from Microsoft's Planetary Computer, which needs no account.

To run the tests on your own computer:

```
pip install numpy pandas shapely pyproj pytest
python -m pytest tests
```

## Files

- `heathome_core.py` has the measuring and scoring functions, with plain-language comments.
- `notebooks/` has the Colab notebooks.
- `tests/` has tests that use small made-up examples.

## Privacy

HeatHome only uses public images and public map data. It does not collect names, addresses or anything about the people who live in a home. Results for single homes are kept out of this public repository (see `.gitignore`). Public maps should show results by park, not by home, and home-level results should go only to programs that offer help, such as cool-roof or air conditioner repair programs.

## Limits

- At about 60 cm per pixel, small objects like rooftop coolers are only a pixel or two wide, so HeatHome focuses on roofs, shade and spacing.
- Landsat surface temperature is measured in 30 meter squares, so it shows how hot an area is, not the temperature inside a home.
- OpenStreetMap does not have every mobile home mapped, so results only cover mapped homes until the image model can find homes by itself.

## Data sources

- OpenStreetMap contributors, through the Overpass API (ODbL licence)
- USDA National Agriculture Imagery Program (NAIP), through Microsoft Planetary Computer (public domain)
- USGS Landsat Collection 2 Level-2 surface temperature, through Microsoft Planetary Computer (public domain)

## AI use

Claude (Anthropic) helped research the problem and wrote first drafts of the code and tests, which the team reviewed, ran and tested.

## HeatHome V2 (in development)

See the [V2 development guide](v2/README.md) for the new park-disjoint, independent-human-label evaluation workflow and the aggregate-only research dashboard. V1 results are retained unchanged. The V2 notebook has not yet been run on the private research data.

Generate and open the public dashboard with `python dashboard/build.py` and `dashboard/index.html`.

Phase 2 adds the [blinded label-collection notebook](notebooks/HeatHome_5_phase2_label_collection.ipynb) and the [controlled model benchmark](notebooks/HeatHome_6_phase2_model_benchmark.ipynb). See the V2 guide for the 500-label target, park-disjoint (train/development/calibration/test) protocol and privacy requirements.

Additional V2 work includes a GPU [automatic AI-label pilot](notebooks/HeatHome_7_automatic_training_pilot.ipynb), [independent external-county evaluation](notebooks/HeatHome_8_external_county_validation.ipynb), and [environmental exposure sensitivity analysis](notebooks/HeatHome_9_exposure_sensitivity_and_indoor_validation.ipynb). The CPU-only pilot is available using `python -m v2.cpu_pilot /private/path/to/heathome_output`.

**V2 experimental results (Dec 19, 2026):** the actual CPU and CNN AI-label pilots, preliminary human-label audit/CV, and three-county exposure sensitivity analysis are documented in [results/v2](results/v2/README.md). The results reveal severe label disagreement and lower-than-target empirical uncertainty coverage; independent human validation remains essential.
