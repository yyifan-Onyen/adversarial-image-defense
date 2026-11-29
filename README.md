# Learned Fusion Detection and Selective Purification for Adversarial Images

An empirical study of input-side defenses for a clean-trained CIFAR-10 classifier. Following the [final project proposal](docs/final-project-proposal.pdf), the project is a controlled test of whether **detection gains translate into useful accuracy after accounting for latency and attack adaptation**.

This repository is the workspace for Team 5's CSCI 8000 final project at the University of Georgia. The [experimental protocol](docs/experimental-protocol.md) records the data split, components, attacks, and metrics; the [results report](docs/progress-report.md) contains every measured number.

**Current state (November 18, 2026):** All proposal experiments have been run on the official CIFAR-10 test set: the 10,000-image matched evaluation (clean, FGSM, PGD at 4/255 and 8/255), C&W L2 on a fixed 1,000-image subset, a white-box adaptive evaluation on a fixed 1,000-image subset, and a serving-cost benchmark. Nothing in the test-set runs was used for model selection.

## Design

Every variant uses the same frozen ResNet-18 and the same purifier; only the routing differs.

| Variant | Detector | Purified inputs |
|---|---|---|
| `none` | — | none |
| `max` | Feature squeezing, max-disagreement rule (Xu et al., NDSS 2018) | flagged |
| `fusion` | Feature squeezing, logistic-regression fusion of the three disagreements and the prediction margin | flagged |
| `epsad` | EPS-AD (Zhang et al., ICML 2023): expected perturbation score + deep-kernel MMD | flagged |
| `always` | — | all |

All three detectors are calibrated to a 5% false-positive rate on clean validation images. The squeezing detectors are the weak detectors of the study and EPS-AD the strong one, so the comparison isolates the effect of detection quality on end-to-end accuracy. `max` and `fusion` are the proposal's baseline and learned detector; EPS-AD was added because the two squeezing detectors are too close in quality to answer the research question on their own. The fusion detector is trained on FGSM and PGD at 4/255 as in the proposal; EPS-AD uses its paper's FGSM / FGSM-L2 examples at 1/255. FreqPure and the diffusion model are used as released, without adversarial training; all attacks are our own PyTorch implementations.

The purifier is FreqPure (ICML 2025) on the public `google/ddpm-cifar10-32` diffusion model: diffuse to t = 999, run 100 DDPM steps, and at each step replace the low-frequency amplitude of the clean estimate and constrain its low-frequency phase using a reference image. The released code redraws the reference (input diffused to t = 50, then denoised in one step) at every step, for 200 UNet calls per image. We compute the reference **once** (101 UNet calls); the [results report](docs/progress-report.md#reference-ablation-once-versus-per-step) shows this halves the cost with no measured loss under transfer or adaptive attacks.

```mermaid
flowchart LR
    x[Input image] --> d{Detector<br/>max / fusion / EPS-AD}
    d -->|Unflagged| f[Frozen ResNet-18]
    d -->|Flagged| q[Cross-batch queue]
    q --> p[FreqPure, reference computed once]
    p --> f2[Frozen ResNet-18]
    f --> r[Prediction]
    f2 --> r
```

## Main findings

On the official test set (details and caveats in the [results report](docs/progress-report.md)):

1. **Learned fusion does not consistently beat the max rule.** At the same 5% false-positive rate it is better on FGSM and C&W but worse on PGD (PGD-8 accuracy 25.0% vs 40.1%); both squeezing detectors miss most attacks.
2. **Under transfer attacks, better detection does translate into accuracy.** Raising detector AUROC from 0.76-0.87 (squeezing) to 1.00 (EPS-AD) lifts PGD-8 accuracy from 25.0-40.1% to 80.0%, matching always-on purification (80.3%) while keeping clean accuracy at 91.4% instead of 86.3%.
3. **Selective routing improves throughput only with cross-batch queueing.** At 0-25% attacked traffic, queued EPS-AD routing serves images 2.0-3.9× faster than always-on purification; purifying flagged rows inside each batch gives almost no gain. Above about 75% attacked traffic the detector is pure overhead.
4. **The detection gain does not survive an unseen attack or an adaptive attacker.** EPS-AD detects only 56.8% of C&W L2 examples (routed accuracy 54.1% vs 85.3% for always-on purification). Under white-box adaptive attacks, worst-case accuracy is 0.0% for max and fusion routing, 4.7% for EPS-AD routing, and 23.8% for always-on purification, because routing gives the attacker a way around the purifier.
5. **One-step surrogates overstate diffusion-purification robustness.** Attacking FreqPure through a one-step surrogate leaves 84.0% accuracy; a ten-step surrogate brings it to 31.6% on the same images.

## Reproduce the study

Use Python 3.10 or newer. The tests and the CPU recomputation in step 3 need no GPU; every other step needs a CUDA GPU. The trained weights and the saved per-run outputs of the voting experiments are attached to the [`final-checkpoints` release](https://github.com/yyifan-Onyen/adversarial-image-defense/releases/tag/final-checkpoints); the diffusion model is the public `google/ddpm-cifar10-32` checkpoint. The default seed `2026` splits the 50,000 training images into 45,000 training and 5,000 validation images, and the official test set is used only for final evaluation.

Commands are written for bash (Git Bash on Windows). In PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and call `curl.exe` instead of `curl`. Steps 1 to 4 were checked end to end in an empty directory on Windows with an RTX 5090.

### 1. Set up

```bash
git clone --branch "Ruqing-EPS-AD+FreqPure" https://github.com/yyifan-Onyen/adversarial-image-defense.git
cd adversarial-image-defense
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,hf-data,freqpure]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

On Windows, pip installs a CPU-only PyTorch and the last line prints `False`. Install a CUDA build before running any GPU step; this is the command we tested, with Python 3.13 and an RTX 5090:

```powershell
python -m pip install "torch==2.13.0+cu130" "torchvision==0.28.0+cu130" --index-url https://download.pytorch.org/whl/cu130
```

### 2. Download the trained weights and the diffusion model

```bash
mkdir -p checkpoints runs/vote
base=https://github.com/yyifan-Onyen/adversarial-image-defense/releases/download/final-checkpoints
for f in classifier.pt epsad.pt detector.json detector.features.npz; do
  curl -L --fail -o checkpoints/$f $base/$f
done
hf download google/ddpm-cifar10-32 config.json diffusion_pytorch_model.safetensors \
  --local-dir checkpoints/ddpm-cifar10-32
python -m pytest -q
```

The last line runs 24 tests on the CPU in under a minute.

### 3. Recompute the reported voting results without a GPU

The release also holds the classifier logits of every purification run in the voting experiments, so their results can be recomputed in seconds.

```bash
base=https://github.com/yyifan-Onyen/adversarial-image-defense/releases/download/final-checkpoints
for f in vote-test.npz vote-cw.npz vote-adaptive.npz vote-gate.npz vote-val1000.npz; do
  curl -L --fail -o runs/vote/$f $base/$f
done
python scripts/vote_arbitrated_replay.py
python scripts/vote_runs.py --analyze runs/vote/vote-test.npz
python scripts/vote_runs.py --analyze runs/vote/vote-cw.npz
python scripts/vote_adaptive.py --analyze runs/vote/vote-adaptive.npz
python scripts/vote_gate_attack.py --analyze runs/vote/vote-gate.npz
```

Each command writes a JSON file under `runs/vote/` whose results equal those in the file of the same name under `results/final/`.

### 4. Quick GPU check

```bash
python scripts/vote_runs.py --split test --examples 1000 --runs 3 \
  --conditions clean pgd_8_255 --output runs/vote/check.json
```

This takes about three minutes on an RTX 5090. The first GPU command also downloads CIFAR-10 through TorchVision into `data/`, which took half an hour in our test; `bash scripts/download_cifar10_parquet.sh data` fetches a pinned Hugging Face mirror instead. Expect about 91% for `clean` under EPS-AD routing, and about 80% with a single purification and 82% with a 3-vote for `pgd_8_255` under always-on purification.

### 5. Full experiments

These commands produced the committed results on an RTX 5090. They write to the ignored `runs/` directory; the committed copies are under `results/final/`, `results/validation/`, and `results/preliminary/`.

The five-variant study of November 18:

```bash
# Squeezer ablation
adversarial-image-defense ablate-squeezers --feature-cache checkpoints/detector.features.npz
# 10,000-image transfer evaluation and 1,000-image C&W (about 80 minutes)
adversarial-image-defense evaluate --epsad checkpoints/epsad.pt \
  --output runs/final-freqpure/evaluation.json
# Four white-box adaptive attacks on 1,000 test images (about 3 hours)
adversarial-image-defense adaptive-attack --split test --examples 1000 --batch-size 125 \
  --output runs/final-freqpure/adaptive.json
# Serving cost with one purification per image (about 25 minutes)
adversarial-image-defense benchmark-latency --split test --examples 1024 \
  --output runs/final-freqpure/latency.json
```

The validation-only reference ablation, with the settings recorded in its result files:

```bash
# Three reference modes: 1,000 images under transfer attacks, 256 under an adaptive attack with a one-step surrogate
adversarial-image-defense probe-purifier --purifier configs/freqpure.json \
  --examples 1000 --batch-size 125 --adaptive-examples 256 --output runs/reference-ablation/per_step.json
adversarial-image-defense probe-purifier --purifier configs/freqpure-ref-once.json \
  --examples 1000 --batch-size 125 --adaptive-examples 256 --output runs/reference-ablation/once.json
adversarial-image-defense probe-purifier --purifier configs/freqpure-ref-eps.json \
  --examples 1000 --batch-size 125 --adaptive-examples 256 --output runs/reference-ablation/eps.json
# per_step and once again, 256 images under an adaptive attack with a ten-step surrogate
adversarial-image-defense probe-purifier --purifier configs/freqpure.json \
  --examples 256 --adaptive-examples 256 --adaptive-surrogate-steps 10 \
  --output runs/reference-ablation/per_step-surrogate10.json
adversarial-image-defense probe-purifier --purifier configs/freqpure-ref-once.json \
  --examples 256 --adaptive-examples 256 --adaptive-surrogate-steps 10 \
  --output runs/reference-ablation/once-surrogate10.json
# Draw-to-draw variation of the reference in the low band (256 images, 16 draws)
python scripts/reference_variability.py
```

The voting, arbitrated-mode, and fifth-attack experiments of November 27 to 28:

```bash
# Validation run that fixed the 3-vote setting, then the test set (about 2 hours) and C&W (about 10 minutes)
python scripts/vote_runs.py --split validation --examples 1000 --runs 7 \
  --output runs/vote/vote-val1000.json
python scripts/vote_runs.py --split test --examples 10000 --runs 5 \
  --output runs/vote/vote-test.json
python scripts/vote_runs.py --split test --examples 1000 --subset-seed-offset 1 \
  --conditions cw_l2 --runs 5 --output runs/vote/vote-cw.json
# Arbitrated mode replayed on the two test-set runs above (CPU, seconds)
python scripts/vote_arbitrated_replay.py
# Serving cost with one purification (about 22 minutes) and with a 3-vote (about 35 minutes), run back to back
adversarial-image-defense benchmark-latency --split test --examples 1024 \
  --output runs/vote/latency-single.json
adversarial-image-defense benchmark-latency --split test --examples 1024 \
  --purifier configs/freqpure-ref-once-vote3.json --output runs/vote/latency-vote3.json
# Four adaptive attacks with votes (about 3 hours), then the fifth, gate-aware attack (about 3.5 hours).
# Both resume after an interruption; the second reads the candidates saved by the first.
python scripts/vote_adaptive.py --output runs/vote/vote-adaptive.json
python scripts/vote_gate_attack.py --output runs/vote/vote-gate.json
```

To retrain instead of downloading the weights, run `adversarial-image-defense train-classifier --epochs 20`, then `fit-detector --classifier checkpoints/classifier.pt` and `fit-epsad --classifier checkpoints/classifier.pt`, before anything else. These commands overwrite the files in `checkpoints/`. GPU training is not bit-reproducible, so the retrained weights give slightly different numbers, and the saved runs on the release no longer correspond to them.

`evaluate`, `adaptive-attack`, and `benchmark-latency` default to the once-reference FreqPure spec in [`configs/freqpure-ref-once.json`](configs/freqpure-ref-once.json); [`configs/freqpure.json`](configs/freqpure.json) is the released per-step reference, and [`configs/freqpure-ref-once-vote3.json`](configs/freqpure-ref-once-vote3.json) purifies every routed image three times in parallel and takes the majority vote. `--device auto` selects CUDA, then Apple MPS, then CPU. Checkpoints, data, and run output are ignored by Git. Validation-split runs (`--split validation`) are for integration checks and model selection only.

## Earlier design

The proposal's first purifier was a small residual autoencoder trained with reconstruction, classification, and identity losses (`train-purifier`). It recovered at most 69% attacked accuracy on validation while lowering clean accuracy to 80.5%, so it was replaced by FreqPure before any test-set evaluation; its validation results are kept in the [results report](docs/progress-report.md#superseded-autoencoder-purifier). The planned purifier-loss ablation applied to that trained autoencoder and is replaced by the FreqPure reference ablation.

## Limitations

All results are empirical, from one seed and one classifier; nothing here is certified robustness. The adaptive attacks are strong standard choices (Selective PGD with exact EPS-AD gradients, BPDA for squeezers, EOT-PGD through a ten-step FreqPure surrogate) but not a proof of a lower bound. JPEG squeezing runs on the CPU through libjpeg (0.09 ms per image; a GPU nvJPEG path was slower and changed the features). Latency depends on the GPU and the batch size.

## Team

Ruqing Liu, Yifan Zhou, and Xinliang Li.

## License

No license has been selected. Public visibility does not grant permission to reuse the code or project materials.
