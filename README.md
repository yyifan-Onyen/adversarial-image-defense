# Learned Fusion Detection and Selective Purification for Adversarial Images

An empirical study of input-side defenses for a clean-trained CIFAR-10 classifier. Following the [final project proposal](docs/final-project-proposal.pdf), the project is a controlled test of whether **detection gains translate into useful accuracy after accounting for latency and attack adaptation**.

This repository is the workspace for Team 5's CSCI 8000 final project at the University of Georgia. The [final report](docs/final-report.md) presents the complete study, results, and analysis; the [experimental protocol](docs/experimental-protocol.md) records the data split and baseline setup, and [docs/progress-report.md](docs/progress-report.md) preserves the earlier five-variant progress report.

**Current state:** All experiments are complete on the official CIFAR-10 test set and archived under [`results/`](results): the five-variant single-run baseline (`evaluation.json`, `adaptive.json`, `latency.json`) and the matched voting, arbitrated-mode, queued 3-vote latency, and five-attack white-box suite (`vote-test.json`, `vote-cw.json`, `vote-arbitrated-replay.json`, `latency-single.json`, `latency-vote3.json`, `vote-adaptive.json`, `vote-gate.json`). Nothing in the test-set runs was used for model selection.

## Design

Every variant uses the same frozen ResNet-18 classifier and the same FreqPure purifier; only the detector, routing, number of purifications, and label arbitration differ.

| Mode / Variant | Detector | Purification & decision policy |
|---|---|---|
| `none` | — | None (raw classifier prediction) |
| `max` | Feature squeezing, max-disagreement rule (Xu et al., NDSS 2018) | Purify flagged inputs (1 run) |
| `fusion` | Feature squeezing, logistic-regression fusion of 3 disagreements + margin | Purify flagged inputs (1 run) |
| `epsad` (compute-saving) | EPS-AD (Zhang et al., ICML 2023): EPS + deep-kernel MMD | Flagged inputs: 1 run or 3-run majority vote with cross-batch queueing; unflagged: raw prediction |
| `infer_arbitrated` (arbitrated) | EPS-AD | Flagged inputs: 3-run majority vote; unflagged: purify once, keep raw if it agrees, else run 2 more purifications and overturn raw only on 3-of-3 unanimity |
| `always` | — | Purify every input (1 run baseline, or 3-run majority vote) |

All three detectors are calibrated to a 5% false-positive rate on the 5,000 clean validation images. The squeezing detectors are the weak detectors of the study and EPS-AD the strong one, isolating the effect of detection quality on end-to-end accuracy. `max` and `fusion` are the proposal's baseline and learned detector; EPS-AD was added because the two squeezing detectors are too close in quality to answer the research question on their own. The fusion detector is trained on FGSM and PGD at 4/255; EPS-AD uses its paper's FGSM / FGSM-L2 examples at 1/255. FreqPure and the diffusion model are used without adversarial training; all attacks are native PyTorch implementations (no ART).

The purifier is FreqPure (Pei et al., ICML 2025) on the public `google/ddpm-cifar10-32` diffusion model: diffuse to `t = 999`, run 100 DDPM steps, and at each step replace the low-frequency amplitude of the clean estimate and project its low-frequency phase within ±0.3 rad of a reference image. The released code redraws the reference (`t = 50`, one-step denoised) at every step (200 UNet calls/image). We compute the reference **once** (101 UNet calls/image), halving cost with no measured accuracy loss under transfer or adaptive attacks (see [final report, Section 4.2](docs/final-report.md#42-design-time-validation-ablations-validation-split-only)).

```mermaid
flowchart LR
    x["Input image"] --> d{"Detector<br/>max / fusion / EPS-AD"}
    d -->|"Unflagged (routed)"| f["Frozen ResNet-18"]
    d -->|"Flagged"| q["Cross-batch queue"]
    q --> p["FreqPure (ref once, 1 or 3 runs)"]
    p --> f2["Frozen ResNet-18"]
    f --> r["Prediction"]
    f2 --> r
```

## Main findings

Full tables, 95% paired bootstrap intervals, and batch provenance are in the [final report](docs/final-report.md):

1. **Learned fusion does not consistently beat the max rule (five-variant single-run baseline).** At 5% validation FPR, `fusion` improves over `max` on FGSM and C&W but drops on PGD (PGD-8 accuracy `25.0%` vs `40.1%`); both squeezing detectors are weak (AUROC `0.756–0.870`).
2. **Under transfer attacks and low attack traffic, strong detection + cross-batch queueing + selective 3-run voting pays off (matched voting batch).** With EPS-AD (AUROC `1.000`), 3-run majority voting lifts 10,000-image test accuracy over single-run purification by `+1.8` to `+2.1` points (FGSM-4 `81.8% -> 83.6%`, FGSM-8 `76.0% -> 78.0%`, PGD-4 `82.8% -> 84.6%`, PGD-8 `80.1% -> 81.9%`) while keeping clean accuracy at `91.5%` vs `86.4%` for single-run always-on purification. With cross-batch queueing at 0% / 10% / 25% attacked traffic, EPS-AD + 3-vote runs in `9.9 / 17.5 / 28.1 ms/image` vs `28.6 / 28.5 / 28.5 ms/image` for single-run always-on purification; purifying inside each batch saves little.
3. **Detection gains break down under unseen attacks and white-box adaptive attacks.** EPS-AD flags only `58.2%` of C&W L2 inputs (`56.5%` compute-saving accuracy vs `85.8%` for single-run always-on purification). Across five $L_\infty = 8/255$ white-box attacks (1,000 test images), worst-case accuracy for compute-saving EPS-AD routing collapses to `3.8%` vs `20.8%` for single-run always-on purification, and 3-run voting does not help under white-box EOT attacks (`purify`: `23.1% -> 22.5%`).
4. **The arbitrated mode (`infer_arbitrated`) recovers missed attacks while keeping clean accuracy, but does not save compute and yields no significant white-box robustness gain.** On unflagged images whose first purification contradicts the raw label, only `26.2%` of clean inputs reach 3-of-3 unanimity versus `73.8%` of missed C&W inputs (`96.8%` accurate when unanimous). Requiring 3-of-3 unanimity keeps clean accuracy at `91.0%`, lifts C&W from `56.5%` to `80.8%` (`+24.3` points), and brings five-attack worst-case accuracy back to `21.4%` (tied with single-run always-on `20.8%`, 95% CI `[-0.04, +1.20]`). However, it requires more compute than single-run always-on purification (`1.34` mean purifications and an estimated `155.7` UNet calls per clean image vs `101`, serving latency unmeasured) and scores `45.0%` vs `55.9%` (`-10.9` points) on the gate-aware fifth attack `evade_gate`.
5. **One-step surrogates severely overstate diffusion-purification robustness.** On validation (256 images), a 1-step surrogate leaves `84.0%` accuracy on the 100-step purifier; a 10-step surrogate drops it to `31.6%` on the same images.

## Requirements and dependencies

- **Python:** 3.10 or newer (end-to-end tested with Python 3.13 on Windows + NVIDIA GeForce RTX 5090, CUDA 13.0).
- **Core dependencies** ([`pyproject.toml`](pyproject.toml)): `torch>=2.3`, `torchvision>=0.18`, `numpy>=1.26`, `scikit-learn>=1.4`, `scipy>=1.11`, `pillow>=10` (CPU `libjpeg`), `tqdm>=4.66`.
- **Optional extras** (`pip install -e ".[dev,hf-data,freqpure]"`): `pytest>=8` (`dev`), `pyarrow>=15` (`hf-data`), `diffusers>=0.30` and `safetensors>=0.4` (`freqpure`), plus `huggingface_hub` (`hf` CLI) for downloading `google/ddpm-cifar10-32`.
- **Tested versions used for the reported results:** `torch==2.13.0+cu130`, `torchvision==0.28.0+cu130`, `numpy==2.5.2`, `scikit-learn==1.9.1`.
- **Hardware:** Unit tests and offline voting/arbitrated recomputation (step 3 below) run on CPU only; all training, attack generation, and latency benchmarks require a CUDA GPU.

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

The five-variant single-run baseline:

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

The voting, arbitrated-mode, and fifth-attack experiments:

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

## Demo

[`demo/index.html`](demo/index.html) is a single offline page: open it in a browser, with no server and no network. It shows where each image leaves the arbitrated mode. A table gives, for six kinds of input (clean, PGD 8/255, C&W L2, and the white-box attacks `evade_epsad`, `purify`, and `evade_gate`), the share of 1,000 test images that left through each of the rule's nine exits. Selecting a cell walks through real images from that cell: the input and its amplified perturbation, the raw prediction, the EPS-AD score against the threshold, every purification run that path used, the rule that fired, and the output and diffusion-model call count of each mode.

The committed page was generated on November 29, 2026 on an RTX 5090 with the released weights. To regenerate it (roughly ten minutes on that GPU):

```bash
python scripts/export_demo.py
```

The script uses the 1,000-image subset of the adaptive evaluation. It generates the PGD and C&W inputs itself and reads the three white-box inputs from `runs/vote/vote-adaptive.candidates.npz` and `runs/vote/vote-gate.candidates.npz`, which `scripts/vote_adaptive.py` and `scripts/vote_gate_attack.py` write in step 5; without those two files the white-box columns are left out. Up to four images per cell are drawn at random with a fixed seed, none are picked by hand. The shares on the page are the counts of that one run (one detector draw and three purification runs per image), so they differ from the averaged tables in the report by sampling noise. The run also writes `demo/demo-data.json` (not committed); after editing `demo/template.html`, `python scripts/export_demo.py --from-data demo/demo-data.json` rebuilds the page without rerunning the models.

## Earlier design

The proposal's first purifier was a small residual autoencoder trained with reconstruction, classification, and identity losses (`train-purifier`). It recovered at most 69.3% PGD accuracy on validation while lowering clean accuracy to 80.5%, so it was replaced by FreqPure before any test-set evaluation; its validation results are archived in [`results/validation/autoencoder-30epoch-val1000.json`](results/validation/autoencoder-30epoch-val1000.json) and summarized in [final report, Section 4.2](docs/final-report.md#42-design-time-validation-ablations-validation-split-only). The planned purifier-loss ablation applied to that trained autoencoder and was replaced by the FreqPure reference ablation.

## External code and resources

- **Dataset:** CIFAR-10 (Krizhevsky, 2009), loaded via TorchVision or the pinned Hugging Face mirror `uoft-cs/cifar10@0b2714987fa478483af9968de7c934580d0bb9a2` (`scripts/download_cifar10_parquet.sh`).
- **Pretrained diffusion model:** [`google/ddpm-cifar10-32`](https://huggingface.co/google/ddpm-cifar10-32) (Ho et al., NeurIPS 2020), loaded via Hugging Face `diffusers` and kept frozen throughout all experiments.
- **Prior methods and reference repositories:** The classifier architecture (ResNet-18, He et al., CVPR 2016), Feature Squeezing (Xu et al., NDSS 2018), EPS-AD (Zhang et al., ICML 2023; [`ZSHsh98/EPS-AD`](https://github.com/ZSHsh98/EPS-AD)), FreqPure (Pei et al., ICML 2025; [`GaozhengPei/FreqPure`](https://github.com/GaozhengPei/FreqPure)), multi-run ensemble voting, and standard attack paradigms (FGSM, PGD, C&W L2, BPDA, Selective PGD, EOT-PGD) are existing work. All attacks are native PyTorch implementations; although the proposal mentioned ART, ART is not used.
- **Typeface of the demo page:** Archivo (The Archivo Project Authors, SIL Open Font License 1.1), embedded in `demo/template.html`.
- **AI coding tools disclosure:** Our unified PyTorch re-implementations of Feature Squeezing, EPS-AD, and FreqPure, the white-box adaptive evaluation components (including `evade_gate`), and the demo page and its export script were written with the assistance of AI coding tools. Experimental design, ablation hypotheses, queueing and arbitration rules, verification, and interpretation were carried out by the team.

## Limitations

- **Empirical upper bounds, not certified robustness:** All adaptive results—including for `infer_arbitrated`—hold only for the five specific white-box attacks tested (`evade_epsad`, `evade_max`, `evade_fusion`, `purify`, `evade_gate`) and are not a proof of a robustness lower bound.
- **No measured serving latency for the arbitrated mode:** Cost for `infer_arbitrated` is estimated from mean purifications and UNet call counts (`20 + 101 × mean_purifications`), not benchmarked in a live queued serving loop; the mode does not save compute.
- **Single dataset, seed, and classifier:** All experiments use CIFAR-10, one train/validation split seed (`2026`), and one frozen clean-trained ResNet-18.
- **No joint cross-family evasion attack:** We did not evaluate a combined attack attempting to evade Feature Squeezing and EPS-AD simultaneously.
- **Throughput vs. tail latency and hardware dependence:** Queued benchmarks measure average stream throughput (`ms/image`), not per-image waiting tail latency (p95/p99) in the queue; timings depend on GPU and batch size. JPEG squeezing runs on CPU via `libjpeg` (`0.09 ms/image`; nvJPEG was slower at 32×32 and changed the features).
- **Minor implementation differences from prior releases:** We use `google/ddpm-cifar10-32` instead of `score_sde` NCSN++, implement FreqPure's paper-specified ±0.3 rad low-frequency phase projection rather than the exact phase overwrite in the authors' script (`delta=0` recovers the script's behavior), and implement all attacks natively in PyTorch without ART.

## Team

CSCI 8000 Team 5 (University of Georgia): **Ruqing Liu**, **Yifan Zhou**, and **Xinliang Li**.  
Individual member contributions are recorded in [Section 7 of the final report](docs/final-report.md#7-team-member-contributions).

## License

No license has been selected. Public visibility does not grant permission to reuse the code or project materials.
