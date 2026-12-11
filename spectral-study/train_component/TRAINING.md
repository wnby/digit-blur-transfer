# Convolutional training

From the project directory containing `train_component`, `data_prep`, and `cache`, run:

```console
python train_component/neural_training.py --datasets usps mnist --seeds 17 29 43 --arms clean pooled matched --device cuda
```

The dataset module opens only the official training files. Change `--cache`, `--checkpoint-dir`, or `--data-module-dir` to use another directory. Use `--device cpu` to train without CUDA. Completed checkpoints are reused when their matching per-epoch CSV is present; use an empty checkpoint directory for an independent run.

The CNN has 85,450 trainable parameters. Two padded 3-by-3 convolution/ReLU/2-by-2 max-pool blocks produce 24 then 48 channels. A 4-by-4 adaptive average pool feeds a hidden layer of width 96 with ReLU and a ten-class output. The 4-by-4 USPS feature map needs no spatial change. On the 7-by-7 MNIST map, the four intervals along each axis are [0,2), [1,4), [3,6), [5,7). Separable linear maps average precisely those bins. This permits deterministic CUDA backward on the installed version of PyTorch.

For each dataset/seed, the three fits use identical initial parameters and identical permutations of the training rows. A separate CPU generator selects one of five blur widths independently and uniformly for every row and epoch in the pooled arm. The matched arm uses only relative width 0.15. Pooled and matched training use 8-bit rounding after the reflected-boundary heat filter, including at zero width. The clean fit uses the original normalized features. Training uses batch size 256; the final partial batch is retained. Each fit starts from scratch, uses all training rows, and saves the final epoch.

AdamW starts at 0.001 with weight decay 0.0001. The epoch-level cosine schedule reaches 0.0001 during the final training epoch. MNIST uses eight epochs and USPS uses sixteen. Cross-entropy and training accuracy in the CSV are computed on the seen, pre-update minibatch predictions. All computations in the CNN use float32 with TF32 disabled. The DCT filter uses float64 internally before rounding. The checkpoint records the initialization fingerprint, seed, dataset, training condition, epoch count, batch size and elapsed training time.

`load_checkpoint(path, device="cpu")` returns a model in evaluation mode. Its forward pass takes a float32 tensor of shape (N, 1, H, W) and returns ten logits per image. To obtain the corruption independently, call `heat_views(x, rho, quantize=True)` on normalized square NumPy images of shape (N, H, W); the output is float32. `training_environment.json` records the package and GPU versions used for the reported run.
