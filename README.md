# Mixing and gradient skew for U-shaped split federated learning

[Open the experiment in Google Colab](https://colab.research.google.com/github/EpiphanyMoment/u-sfl-mixing-skew/blob/main/colab.ipynb)

This PyTorch simulator measures how much label information a server can infer from both directions of a split model. The client owns the network head and classifier. The server runs the middle layers. The client mixes several feature streams before the forward transmission and skews the gradient on the return path. An optional batch rotation is available for ablations.

The default method, **Ours (k=5)**, combines five-stream mixing with backward gradient skew. **Ours + rotation** adds batch rotation to those two mechanisms. It sends five times the single-stream tensor payload at the split. The experiments measure a trade-off between task accuracy and empirical label inference under a specified server view. A server that knows the target direction has additional information. The method gives no formal privacy guarantee. Random seeds are public reproducibility parameters and provide no deployment security.

## Quick start

Use a fresh Python environment with a [compatible PyTorch and torchvision pair](https://pytorch.org/get-started/locally/). A CUDA GPU is recommended for training. The first check runs on CPU with synthetic inputs and requires no datasets.

```bash
git clone https://github.com/EpiphanyMoment/u-sfl-mixing-skew.git
cd u-sfl-mixing-skew
python -m pip install -r requirements.txt
python tests/test_protocol_k.py
```

Torchvision downloads CIFAR-10 or SVHN into `src/data/` and ImageNet initialization weights into its normal cache. To use an existing dataset cache, set `SYDATA` to its root directory. Setting this variable disables automatic dataset downloads. SVHN requires SciPy. No credentials or mounted cloud drive are required.

## Reproduce the fixed comparison

```bash
python src/reproduce.py --device cuda --out runs/main
```

The command trains **six models**. Each of the seeds 640037, 640063 and 640117 runs **Plain** and **Ours (k=5)** for three epochs on CIFAR-10. Both use ImageNet-initialized ResNet-18 with max-pool stride 1 (`pool1`). The simulation uses four clients and batches of 32 targets. Rerunning in the same environment resumes from completed epochs. Use a fresh output directory after changing the code, environment or experimental setup.

To evaluate existing checkpoints, add `--eval-only`. The expected filenames are `<seed>_plain_pool1.pt` and `<seed>_ours_k5_pool1.pt`. Evaluation also recognizes archived checkpoint names and metadata. Use a new directory to train with this version. Use only trusted checkpoints. To evaluate on CPU, choose `--device cpu`.

| Output under `runs/main/` | Contents |
| --- | --- |
| `epochs.csv`, `env.json` | Training history, software versions and source fingerprint |
| `metrics/<arm>/rows.csv` | Individual windows and settings |
| `metrics/<arm>/means.csv` | Within-seed means for development and test splits |
| `metrics/<arm>/evaluation.json` | Environment, checkpoint hashes and test-index hash |
| `metrics/summary.csv` | Mean and sample standard deviation across the three seeds |

### Reading the metrics

- **acc** is task accuracy. **F2**, **B2** and **J2** measure label inference from forward features, returned gradients and their combined kernels. **J3** adds an interaction kernel. All five are percentages. Lower inference accuracy means less leakage to that particular estimator.
- Each evaluation window has 256 labeled references and 768 queries. Ridge regularization is 0.1. The mixed configurations use four settings from two mixing seeds and two position seeds. Plain needs only one setting. Average within each seed before measuring variability across seeds.
- Development targets and auxiliaries are drawn from the training split, separately from training samples. The held-out check uses a fixed permutation of the official CIFAR-10 test split with seed 20261230. Its first 2,048 images supply two target windows. The next 4,096 supply auxiliary images reused across windows.
- `src/reference.json` contains historical development means for a configuration check. They do not enter training or the reported scores. A large deviation produces a warning. Retain all seeds and investigate the configuration before interpreting results.

The original comparison used archived Plain checkpoints evaluated on CPU and a five-stream rerun on a Colab Tesla T4 (Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, NumPy 2.4.6, NetworkX 3.7). The command above trains both arms from scratch in your environment. Software and hardware can affect the exact scores.

## Development experiments

For a single training run and a development evaluation, use the same seed, arm and dataset in both commands.

```bash
python src/train_k.py --jobs ours_k5.pool1 --epochs 3 --minutes 0 --seed 640037 --device cuda --out runs/dev
python src/eval_k.py --ckpt runs/dev/640037_ours_k5_pool1.pt --arm ours_k5 --seed 640037 --device cuda --no-pos --out runs/dev/640037_ours_k5.csv
```

Repeat for the three seeds. Use `--settings 0` for single-stream arms. For a quick check, add `--wins 0 --settings 0`. Omit `--no-pos` to include the more expensive feature recovery diagnostics on mixed arms. Oracle scores use privileged information. `F3rnd` is a uniform-attribution estimate based on an oracle-trained classifier.

### Method names and commands

The first column follows the paper. Pass the identifier in the second column to `--arm` for evaluation. Append `.pool1` for training, for example `--jobs ours_k5.pool1 ours_rotation_k5.pool1`.

| Method in the paper | Command identifier | Configuration |
| --- | --- | --- |
| Plain | `plain` | Unprotected single stream |
| Skew only | `skew` | Backward gradient skew alone |
| Mix only | `dual5` | Five-stream forward mixing alone |
| Ours (k=3) | `ours_k3` | Mixing and gradient skew |
| **Ours (k=5, default)** | **`ours_k5`** | Mixing and gradient skew |
| Ours (k=9) | `ours_k9` | Mixing and gradient skew |
| Ours + rotation (k=5) | `ours_rotation_k5` | Mixing, gradient skew and batch rotation |

Additional rotation experiments use `ours_rotation_k3` and `ours_rotation_k9` for **Ours + rotation** with three and nine streams, respectively.

| Baseline | Command identifiers | Configuration |
| --- | --- | --- |
| Marvell | `marv_50`, `marv_100`, `marv_400`, `marv_1600`, `marv_6400` | One-vs-rest adaptation of [Marvell](https://arxiv.org/abs/2102.08504), with budget multipliers 0.5, 1, 4, 16 and 64 |
| Noise (forward or backward) | `dpc_f4`, `dpc_b4` | Forward-only or backward-only clipping and Gaussian noise |
| Noise (both channels) | `dpc_j1`, `dpc_j2`, `dpc_j4`, `dpc_j8` | Two-channel noise sensitivity checks |

### Additional experiments

Keep a separate directory for each study so the checkpoints remain distinct.

| Experiment | Identifiers | Extra arguments |
| --- | --- | --- |
| SVHN, ResNet-18 | `ours_k3`, `ours_k5`, `ours_rotation_k3`, `ours_rotation_k5` | `--data svhn` for training and evaluation |
| CIFAR-10, VGG11-BN | `ours_k3`, `ours_k5` | `--arch vgg11` for training. Evaluation reads the architecture from the checkpoint. |
| Five epochs, CIFAR-10, ResNet-18 | `ours_k5`, `ours_rotation_k5` | `--epochs 5` for training |

**Noise calibration.** The suffix on `dpc_*` is a nominal noise calibration parameter. The two-channel configuration reuses a random seed across channels, which correlates the noise. These runs do not establish an end-to-end differential privacy guarantee. The exploratory `npk_*` option uses label distance correlation and differs from the original NoPeek objective.

## Implementation and checks

- `src/protocol.py` and `src/protocol_k.py` implement the transformations, mixing, decoder and adjoint encoder.
- `src/core_k.py` defines splits, model segments and baselines. `src/train_k.py` handles the client schedule, training and checkpointing.
- `src/eval_k.py` evaluates development windows. `src/holdout.py` evaluates the fixed comparison. `src/reproduce.py` orchestrates the runs and aggregates metrics.

```bash
python tests/test_protocol_k.py
python tests/test_train_k.py
python tests/test_supp.py
python tests/test_svhn_layout.py
python tests/test_pos_synth.py
```

The checks cover decoder and adjoint identities, gradient skew geometry, schedules, training steps, baselines, SVHN tensor layout and synthetic feature recovery. The supplementary test uses pretrained ResNet-18 weights and may download them on first use.

## License

The code is distributed under the [MIT License](LICENSE). Datasets and pretrained weights remain subject to their respective terms.
