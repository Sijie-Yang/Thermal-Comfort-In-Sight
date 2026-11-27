# Data dictionary

Singapore street-view materials for [Thermal Comfort in Sight](https://doi.org/10.1016/j.buildenv.2025.112569) (VATA).

| Path | Description |
|------|-------------|
| `perception_survey/raw/{dim}.csv` | Pairwise comparisons used by Code 1 (`image 1`, `image 2`, `selected image`) |
| `perception_survey/ranked/{dim}.csv` | Full-sample TrueSkill (`Filename`, `Mu`, `Sigma`, `Score` on 0–5) |
| `training_features/svi_scores.csv` | 500 survey images: 21 perception scores + 59 image features |
| `training_features/Features.csv` | Image-feature block only (Code 2) |
| `training_features/TrainingFeatures_{dim}.csv` | Features + one TrueSkill score |
| `training_features/kfold_splits/` | Frozen 60/20/20 and 5-fold index files (Code 3) |
| `images/survey/` | 500 survey SVIs (not in git; Hugging Face dataset `sample_images/`) |
| `model_outputs/best_model.pth` | Code 4 checkpoint (not in git; Hugging Face dataset `model_outputs/` and model repo) |

**Perception dimensions:** `thermal_comfort` (VATA), `comfort`, `temp_intensity`, `sun_intensity`, `humidity_inference`, `wind_inference`, `traffic_flow`, `greenery_rate`, `shading_area`, `material_comfort`, `imageability`, `enclosure`, `human_scale`, `transparency`, `complexity`, `safe`, `lively`, `beautiful`, `wealthy`, `boring`, `depressing`.

**Image features (59):** Cityscapes-style `seg_*` proportions, COCO-style `det_*` counts, colour/texture statistics, and selected Places365 `scene_*` probabilities. Column order matches UrbanCode `comfort()` (`iloc[:, 22:81]`).

**Image naming:** survey files are `{id}_{longitude}_{latitude}.jpg`. Pairwise CSVs may use hyphenated equivalents; Code 1 standardises both.

## Pairwise files: two survey batches

Each file in `perception_survey/raw/` combines two survey batches:

| File | First batch (rows) | Second batch (rows) |
|------|--------------------|---------------------|
| `thermal_comfort.csv`, `comfort.csv` | 1–3,096 | 3,097–5,096 |
| `greenery_rate.csv` | 1–516 | 517–2,016 |
| the other 18 files | 1–516 | 517–2,516 |

First-batch rows come in groups of three that share one image. The export of that batch saved the chosen image first, so `image 1` was the chosen image in 86–100% of those rows, which can be mistaken for a left-side bias. Since 2026-11-27 the two images in each first-batch row are listed in filename order, so the column order carries no information about the choice.

- `selected image` is the recorded choice in both batches and is unchanged. Row order is unchanged too, so every TrueSkill score in `ranked/` is identical.
- Do not read `image 1` / `image 2` in the first batch as the left/right position on screen.
- Cross-check: TrueSkill scores fitted on the second batch alone predict the first batch's choices about as well as they predict held-out second-batch choices (for example 86% for `greenery_rate` and 82% for `shading_area`, against 74–82% held-out accuracy within the second batch).
