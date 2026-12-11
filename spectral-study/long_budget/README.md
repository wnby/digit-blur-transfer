# Fourfold training budget

This follow-up tests whether extra training changes the comparison between calibration and training with blur. The protocol was recorded after the original primary results. [Follow-up protocol commit](https://github.com/wnby/digit-blur-transfer/commit/bc4b6c747160418ecaa3f2cacf0ee89c43f04d50)

All three training arms start from scratch at each of seeds 17, 29 and 43. MNIST uses 32 epochs and USPS 64, extending each arm's original epoch and optimizer-update counts fourfold. Epochs are the only training setting changed. Each new run's cosine learning-rate schedule spans its complete extended budget. Every arm processes every training row once per epoch at batch size 256 with the last partial batch included.

From the directory containing the experiment code, run:

```shell
python long_budget/run_long.py
```

The script imports the original trainer and uses a dedicated checkpoint directory at `runs/long_checkpoints`. It scores reflecting heat blur with relative width 0.15 and 8-bit rounding. All four evaluations share the original 512 unlabeled calibration rows and the remaining test rows. The clean-trained CNN is evaluated on both the raw blurred inputs and the noise-compensated DCT inputs. The pooled and matched training arms are each evaluated on the raw blurred inputs.

`results/scores.csv` contains the correct counts and accuracies for every dataset, seed, and method. Files `results/mnist.npz` and `results/usps.npz` store test IDs, calibration IDs, evaluation labels, and a seed-by-image prediction array for each method. The training logs under `results/epochs` contain one row per epoch. Use `--score-only` with existing extended checkpoints to regenerate the predictions and score table.

With both budgets' checkpoints available, `python long_budget/compare_budgets.py` verifies the training schedules, initial model weights, row identities and per-seed accuracies. It generates `results/budget_comparison.csv`, averaging the three fixed seeds for each training arm and evaluation method.
