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
