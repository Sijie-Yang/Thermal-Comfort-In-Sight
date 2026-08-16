# Scripts

Helpers imported by Code 1–5.

| File | Role |
|------|------|
| `trueskill_rank.py` | Full-sample TrueSkill (`raw/` → `ranked/`) |
| `features.py` | `Features.csv` / `TrainingFeatures_*.csv` |
| `metrics.py` | Test-set MAE / MSE / RMSE / R² |
| `enrm.py` | Elastic-net inference (IF / VPI / IF+VPI → VATA; IF → each VPI) |
| `mtnnl.py` | Two-stage network: 59 image features + image → 20 VPIs → VATA |
| `config.py` | Paths, dimension names, 60/20/20 split seed |
| `download.py` | Hugging Face survey images + `best_model.pth` |
