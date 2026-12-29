# Working rules
- Never commit CelebA-Spoof images, face crops or `mac_data*.zip`: the license forbids redistribution.
- `scripts/smoke_test.sh` deletes `checkpoints/`, `results/` and `bundle/`. Run it only in a fresh copy.
- Choose thresholds, models and hyperparameters on validation only, never on test. Report mean and std over seeds 0, 1, 2.
- `results 2/` and `results 3/` are the recorded outputs behind the report. Don't edit or regenerate them.
- Pass attack budgets in pixel units (`8/255`), not normalized units.
- Backend tests need no checkpoints: `python -m pytest tests`.
