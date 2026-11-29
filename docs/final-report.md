# Learned Fusion Detection and Selective Purification for Adversarial Images: An Empirical Study

**Course:** University of Georgia — CSCI 8000  
**Team:** Team 5 — Ruqing Liu, Yifan Zhou, Xinliang Li  
**Submission Date:** December 8, 2026

---

## Executive Summary

Input-side adversarial defenses face a practical trade-off: purifying every incoming image with a generative model (*always-on purification*) mitigates many attacks, but degrades clean accuracy and incurs high inference latency. *Selective purification* ("detect first, purify only suspicious inputs") aims to preserve clean accuracy and throughput. Following the research question posed in our [final project proposal](final-project-proposal.pdf)—**on CIFAR-10 with a frozen clean-trained ResNet-18 classifier, how much of the gain from detection survives once serving latency, unseen attacks, and white-box adaptive attacks are taken into account?**—we conduct a controlled empirical study under fixed data splits and identical hardware.

We pair weak detectors (Feature Squeezing with the original `max` rule and our proposed logistic-regression `fusion` rule) and a strong detector (EPS-AD on a public diffusion backbone) with the same frozen classifier and the same diffusion purifier (FreqPure, modified to compute its reference image once rather than per step, cutting UNet calls from 200 to 101). We further evaluate a **compute-saving mode** that combines cross-batch queueing with 3-run majority voting applied only to EPS-AD-flagged images, and an **arbitrated mode** (`DefensePipeline.infer_arbitrated`) that adds a purification check on unflagged inputs. Finally, we run a per-image worst-case white-box adaptive evaluation across five complementary attacks, including a fifth gate-aware attack (`evade_gate`) targeting the arbitrated mode.

Our main empirical findings are:

1. **Under transfer attacks and low attack traffic, strong detection paired with queueing and selective voting delivers clear gains.** Both Feature Squeezing detectors are too weak to protect the classifier (AUROC `0.756–0.870`), and learned `fusion` does not consistently outperform `max` (PGD-8 accuracy `25.0%` vs. `40.1%`, Nov 18 baseline). Replacing squeezing with EPS-AD (AUROC `1.000`) and applying 3-run majority voting to flagged images improves FGSM and PGD accuracy on the 10,000-image CIFAR-10 test set by `+1.8` to `+2.1` percentage points over single-run purification (e.g., PGD-8 rises from `80.1%` to `81.9%`, 95% paired bootstrap CI `[+1.6, +1.9]`), while maintaining `91.5%` clean accuracy (versus `86.4%` for single-run always-on purification). With cross-batch queueing at 0% / 10% / 25% attacked traffic, this mode serves images in `9.9 / 17.5 / 28.1 ms/image`, faster than or matching single-run always-on purification (`28.6 / 28.5 / 28.5 ms/image`, Nov 27–28 matched runs).
2. **Detection gains shrink sharply against an unseen attack (C&W $L_2$) and disappear under white-box adaptive attacks.** EPS-AD flags only `58.2%` of C&W $L_2$ examples, dropping the compute-saving mode to `56.5%` accuracy versus `85.8%` for single-run always-on purification. On the 1,000-image white-box adaptive benchmark ($L_\infty = 8/255$, five attacks), worst-case accuracy for the compute-saving mode collapses to `3.8%` because routing creates a bypass around the purifier. Moreover, 3-run voting provides no benefit under white-box EOT attacks: on `purify`, always-on purification drops slightly from `23.1%` to `22.5%` (`-0.6` points, 95% CI `[-1.2, 0.0]`).
3. **The arbitrated mode recovers most missed attacks while preserving clean accuracy, but it does not save compute and yields no significant robustness gain under white-box attacks.** To prevent missed attacks from passing directly to the raw classifier, the arbitrated mode purifies every EPS-AD-unflagged image once; if the purified label disagrees with the raw prediction, it runs two additional purifications and **overturns the raw prediction only when all three independent purifications agree on the same class (3-of-3 unanimity)**. This rule rests on an empirical difference observed when the first purification contradicts the raw label: clean images usually reflect random purification errors (only `26.2%` reach 3-of-3 unanimity), whereas EPS-AD-missed C&W examples recover the true class consistently (`73.8%` reach unanimity, of which `96.8%` are correct). With this rule, clean accuracy remains `91.0%`, C&W accuracy jumps from `56.5%` to `80.8%` (`+24.3` points, 95% CI `[+21.9, +26.9]`), and five-attack worst-case accuracy recovers from `3.8%` to `21.4%` (essentially tied with single-run always-on purification at `20.8%`; difference `+0.6` points, 95% CI `[-0.04, +1.20]`). However, the arbitrated mode **does not save compute** (`1.34` mean purifications and an estimated `155.7` UNet calls per clean image, exceeding the `101` calls of single-run always-on purification, with actual serving latency unmeasured), and on the gate-aware fifth attack `evade_gate` it scores `45.0%`—`10.9` percentage points below single-run always-on purification (`55.9%`, 95% CI `[-12.2, -9.6]`).

In short, **input-side detect-then-purify defenses improve average-case throughput and clean accuracy, not worst-case white-box robustness.** All robustness numbers reported here are empirical measurements under specific attacks and do not constitute certified robustness or a lower bound.

---

## 1. Problem, Motivation, and Project Goals

### 1.1 Problem Statement and Threat Model
Deep image classifiers remain highly sensitive to small, human-imperceptible pixel perturbations. On CIFAR-10 (32×32 RGB images across 10 classes), our clean-trained ResNet-18 achieves **91.7%** (`0.9171`) accuracy on the 10,000 official test images, yet drops to **0.0%** under 20-step PGD perturbations bounded by $L_\infty = 4/255$ or $8/255$.

In many deployed systems, the downstream classifier is already trained and cannot be retrained with adversarial training. We therefore restrict our scope to **input-side defenses** around a **frozen classifier**: classifier parameters remain untouched, and all detection and purification happen before classification. Attackers are bounded either in $L_\infty$ norm (`4/255` and `8/255`) or by minimal $L_2$ distortion (C&W $L_2$), and are evaluated under two distinct threat models:
- **Transfer attacks**, crafted solely against the undefended classifier without knowledge of the defense;
- **White-box adaptive attacks**, where the attacker knows every defense component, weight, hyperparameter, and threshold, and tailors attacks directly to the defense pipeline.

### 1.2 Motivation
The simplest input-side defense is **always-on purification**, passing every input through a generative purifier before classification. With a strong diffusion purifier such as FreqPure, always-on purification carries two steep penalties:
1. **Clean accuracy loss:** Reconstruction errors reduce clean test accuracy on 10,000 images from `91.7%` to `86.4%` (`results/final/vote-test.json`) or `86.3%` (`results/final/evaluation.json`), a drop of 5.3–5.4 percentage points.
2. **High serving cost:** On an NVIDIA GeForce RTX 5090 at batch size 64, raw classification takes roughly `0.04 ms/image`, whereas single-run always-on FreqPure takes `28.5–29.0 ms/image`—hundreds of times slower.

Selective purification asks whether placing a detector ahead of the purifier can protect clean accuracy and cut compute cost. Our central question is whether those gains still hold once realistic serving latency, unseen attack families, and white-box attack adaptation are accounted for.

### 1.3 Project Goals and Evolution from the Proposal
Our project targets four concrete objectives:
1. Build a controlled comparison pipeline under strict train/validation/test separation combining weak detectors, a strong detector, and a strong purifier around one frozen classifier.
2. Measure clean, standard transfer (FGSM/PGD), and unseen (C&W $L_2$) accuracy across routing, voting, and arbitration policies.
3. Benchmark end-to-end serving latency and throughput across mixed attack traffic fractions (0%–100%), comparing per-batch purification against cross-batch queueing.
4. Evaluate all modes against a comprehensive suite of white-box adaptive attacks—including an attack specifically designed against our own arbitration gate—to establish clear empirical boundaries.

**Changes relative to the [final project proposal](final-project-proposal.pdf)** (all design decisions were made exclusively on the 5,000-image validation split before touching the test set):
- **Purifier replacement:** The proposal's three-term residual autoencoder recovered at most `69.3%` PGD accuracy on validation while dropping clean accuracy to `80.5%` (`results/validation/autoencoder-30epoch-val1000.json`). We replaced it with the pretrained diffusion purifier FreqPure and correspondingly replaced the autoencoder loss ablation with the FreqPure reference-mode ablation.
- **Addition of EPS-AD:** Both Feature Squeezing variants (`max` and `fusion`) proved weak and close in performance (AUROC `0.756–0.870`), leaving too narrow a detection gap to answer the research question. We added EPS-AD—sharing the same diffusion backbone—to contrast weak versus near-perfect detection.
- **Expanded adaptive evaluation, voting, and arbitration:** Rather than one soft-routing surrogate attack, we evaluated per-component white-box attacks (4 base attacks) and later added multi-run voting, the arbitrated mode (`infer_arbitrated`), and a fifth gate-aware attack (`evade_gate`).
- **Native PyTorch attacks (no ART):** Although the proposal mentioned the Adversarial Robustness Toolbox (ART), all attacks (FGSM, PGD, C&W $L_2$, Selective PGD, BPDA, EOT-PGD, and `evade_gate`) were implemented directly in PyTorch without ART.

---

## 2. Background and Relation to Prior Work

### 2.1 Input-Side Detection and Purification
- **Feature Squeezing (Xu et al., NDSS 2018):** Compares the classifier's softmax output on the raw input against outputs on lightly compressed copies (color bit-depth quantization, spatial median smoothing, and JPEG compression) using $L_1$ distances. The original multi-squeezer detector flags an input when the maximum distance (`max` rule) exceeds a threshold. It is very fast but misses a large share of strong iterative and small-$L_2$ attacks.
- **EPS-AD (Zhang et al., ICML 2023):** Uses a pretrained diffusion model to compute the Expected Perturbation Score (EPS)—the mean diffusion score across small noise levels ($T^*=20$ on CIFAR-10)—and trains a deep kernel to maximize MMD test power between clean and adversarial EPS distributions. At test time, an image's score is its MMD to a fixed set of clean reference EPS features.
- **Generative Purification and FreqPure (Samangouei et al., ICLR 2018; Pei et al., ICML 2025):** Whereas Defense-GAN projects inputs onto a GAN manifold via iterative optimization, diffusion purifiers inject Gaussian noise to wash out adversarial perturbations and then denoise back to the data manifold. FreqPure runs 100 DDPM reverse steps and, at each step, replaces the low-frequency amplitude of the predicted clean image $\hat{x}_0$ with that of a reference image while projecting its low-frequency phase within $\pm \delta$ of the reference phase, letting the diffusion model regenerate clean high-frequency details.
- **Multi-Run Ensemble Voting:** Because diffusion purification is stochastic, running multiple independent purifications per image and aggregating via majority vote or mean softmax probability is an established technique (also used in the FreqPure evaluation protocol).

### 2.2 Adaptive Attack Evaluation Principles
Athalye et al. (ICML 2018) and Tramer et al. (NeurIPS 2020) showed that defenses relying on non-differentiable preprocessing or randomness must be evaluated with tailored white-box attacks to avoid false security from obfuscated gradients:
- **BPDA** approximates non-differentiable squeezers with the identity function during backpropagation while keeping exact forward transforms;
- **Selective PGD** (Bryniarski et al., ICLR 2022) follows the classifier loss while an image is still classified correctly and switches to minimizing the detector score once misclassified, crafting inputs that fool the classifier while evading the detector;
- **EOT-PGD** (Lee & Kim, ICCV 2023) averages gradients over multiple random draws per step through a differentiable multi-step purification surrogate, then evaluates candidates on the full stochastic purifier.

### 2.3 Distinction Between Prior Work and Team Contributions

The dataset (CIFAR-10), classifier architecture (ResNet-18), pretrained diffusion checkpoint (`google/ddpm-cifar10-32`), detection/purification methods (Feature Squeezing, EPS-AD, FreqPure), multi-run voting, and standard attack paradigms (FGSM, PGD, C&W, BPDA, Selective PGD, EOT-PGD) are all **existing work**. Within this foundation, our team's specific engineering and research contributions are:

1. **Unified re-implementation of prior components:** Re-implemented Feature Squeezing (`max`), EPS-AD, and FreqPure in a single PyTorch codebase based on the original papers and authors' public repositories, unifying the diffusion backbone on the public `google/ddpm-cifar10-32` checkpoint. AI coding tools were used to assist with implementing these components.
2. **Controlled weak-vs-strong evaluation harness and learned `fusion` detector:** Built a matched evaluation framework around one frozen classifier and one purifier, implementing the proposal's logistic-regression `fusion` detector and contrasting it against `max` and EPS-AD.
3. **Once-computed FreqPure reference optimization:** Reduced FreqPure's per-image diffusion cost from 200 to 101 UNet calls by computing the reference image once before the denoising loop, supported by a three-way reference ablation (`per_step`, `once`, `eps`) and a 16-draw low-band variability analysis.
4. **Cross-batch queueing serving policy and traffic-mix latency benchmark:** Implemented cross-batch queueing for flagged images and measured per-batch versus queued throughput across 0%–100% attacked traffic.
5. **Selective compute allocation for voting:** Applied existing 3-run majority voting exclusively to EPS-AD-flagged images (rather than every image) so that low-attack traffic stays faster than single-run always-on purification.
6. **Quantitative purification-consistency analysis and arbitrated mode (`infer_arbitrated`):** Quantified the disagreement consistency gap between clean images and EPS-AD-missed adversarial examples under FreqPure, and used it to design the 3-of-3 unanimity arbitration rule (alongside a 2-of-3 comparison variant).
7. **Systematic five-attack white-box adaptive evaluation:** Demonstrated that a 1-step diffusion surrogate severely overstates FreqPure robustness compared with a 10-step surrogate, and implemented a fifth gate-aware attack (`evade_gate`) targeting `infer_arbitrated`. AI coding tools were used to assist with implementing the adaptive attack components.

---

## 3. System Design and Implementation

### 3.1 Data Split and Frozen Classifier
Following [experimental-protocol.md](experimental-protocol.md), the 50,000 CIFAR-10 training images are split with fixed seed `2026` into **45,000 training** and **5,000 validation** images. The official **10,000-image test set** is held out from all training, model selection, and threshold calibration. Data are loaded from the pinned SHA-256-checked Hugging Face mirror (`uoft-cs/cifar10@0b2714987fa478483af9968de7c934580d0bb9a2`, with TorchVision fallback).

The classifier is a CIFAR-adapted ResNet-18 (3×3 stride-1 stem, no max-pooling layer), trained from scratch on the 45,000 clean training images for 20 epochs with random 32×32 crops (4-pixel padding), random horizontal flips, and SGD (initial `lr=0.1`, momentum `0.9`, weight decay `5e-4`, cosine annealing). The highest-validation checkpoint (epoch 20; **92.0%** validation accuracy in `results/preliminary/classifier-training.json`; **91.7%** test accuracy in `results/final/evaluation.json`) is frozen as `checkpoints/classifier.pt` for every experiment.

### 3.2 Core Components
1. **Frozen Classifier (ResNet-18):** Maps an input image in $[0,1]^{3\times 32\times 32}$ to 10-class logits/probabilities; never modified after training.
2. **Feature Squeezing (Weak Detectors: `max` and `fusion`):** Applies three transforms to each input—per-channel 4-bit quantization, 3×3 replicate-padded median filtering, and CPU `libjpeg` JPEG compression at quality 50 (`0.09 ms/image`; GPU nvJPEG was slower at 32×32 and altered pixel outputs)—and computes the $L_1$ softmax distance between raw and squeezed predictions plus the raw top-2 prediction margin (4 features total). The `max` rule takes the largest of the three distances; `fusion` fits a logistic regression on 5,000 training images and their alternating `4/255` FGSM and 10-step PGD counterparts. Both thresholds are calibrated on the 5,000 clean validation images using strict `score > threshold` to at most **5% FPR** (`max = 1.9402`, `fusion = 1.6497`, `results/preliminary/detector-calibration.json`).
3. **EPS-AD (Strong Detector):** Uses the frozen `google/ddpm-cifar10-32` UNet (1,000-step linear schedule, $\beta \in [10^{-4}, 2\times 10^{-2}]$) to average diffusion scores $-\epsilon(x_k, k)/\sqrt{1-\bar{\alpha}_k}$ over discrete noise levels $k = 0\ldots 19$ (20 UNet calls per image). A deep kernel (`Discriminator_cifar` 300-dimensional features plus Gaussian kernels) is trained for 200 epochs to maximize MMD test power on the EPS of 10,000 training images versus their `1/255` FGSM and FGSM-$L_2$ versions, storing 500 clean reference EPS tensors. Calibrating to 5% FPR on the 5,000 clean validation images yields threshold **`1.00495`** (`results/final/evaluation.json`).
4. **FreqPure (Diffusion Purifier):** Shares the same frozen `google/ddpm-cifar10-32` UNet with **zero training and zero adversarial data**. Inputs are scaled to $[-1,1]$, diffused to $t=999$, and denoised over 100 evenly spaced DDPM ($\eta=1$) steps. At each step, the clean estimate $\hat{x}_0$ undergoes a 2D FFT; within spectrum radius `10`, its low-frequency amplitude is replaced by the reference image's amplitude and its low-frequency phase is projected to within $\pm 0.3$ rad of the reference phase. The reference is a one-step denoised estimate of the input diffused to $t=50$.
   - **Minor implementation note vs. official code** (documented in [freqpure.py](../src/aidefense/freqpure.py#L22-L25)): The authors' released script overwrites the low-frequency phase with the reference phase before clipping, making it exact replacement. Our implementation follows the paper's projection of $\hat{x}_0$'s own phase within $\pm 0.3$ rad (`delta=0` reproduces the released script).

### 3.3 Four Defense Modes and Key Modifications

All modes share the exact same classifier, detector, and purifier; **they differ only in routing, number of purifications, and label arbitration**:

```mermaid
flowchart TD
    x["Input image x"] --> m1["1. No defense (none)"]
    m1 --> raw1["Frozen ResNet-18 -> Raw prediction"]

    x --> m2["2. Always purify (always)"]
    m2 --> fp1["FreqPure (1 run, 101 UNet calls)"] --> cls2["Frozen ResNet-18 -> Purified prediction"]

    x --> m3["3. Compute-saving mode (epsad_routed_vote3)"]
    m3 --> d3{"EPS-AD detector (20 UNet calls)"}
    d3 -->|"Unflagged"| raw3["Return raw prediction directly"]
    d3 -->|"Flagged"| q3["Cross-batch queue -> FreqPure 3-run vote"] --> out3["Majority-vote prediction"]

    x --> m4["4. Arbitrated mode (infer_arbitrated)"]
    m4 --> d4{"EPS-AD detector (20 UNet calls)"}
    d4 -->|"Flagged"| v4["FreqPure 3 runs -> Majority-vote prediction"]
    d4 -->|"Unflagged"| p1["Run 1 FreqPure purification"] --> cmp{"Matches raw prediction?"}
    cmp -->|"Yes"| keep1["Keep raw prediction (1 purification)"]
    cmp -->|"No"| p2["Run 2 extra purifications (3 total)"] --> unan{"All 3 runs unanimous (3-of-3)?"}
    unan -->|"Yes"| over["Adopt purified prediction"]
    unan -->|"No"| keep2["Keep raw prediction"]
```

Three design and engineering changes drive our evaluation:
1. **Once-computed reference (`once`):** Instead of redrawing the $t=50$ reference at every denoising step (`per_step`, 200 UNet calls/image), we compute it once before the 100-step loop (`once`, 101 UNet calls/image), halving purification cost without measured accuracy loss (Section 4.2).
2. **Cross-batch queueing and parallel 3-run voting:** Because 100 sequential DDPM steps dominate GPU wall time even on small batches, purifying ~3 false positives inside a batch of 64 clean images wastes most of the batch capacity. In [latency.py](../src/aidefense/latency.py) (`queued_stream_predictions`), unflagged inputs return immediately while flagged inputs accumulate across batches and are purified in full batches of 64 (flushing any remainder at stream end). In [pipeline.py](../src/aidefense/pipeline.py#L62-L77), multi-run voting tiles copies into one parallel forward pass, breaking vote ties by mean softmax probability, and allocates this 3× budget strictly to flagged images.
3. **Arbitrated mode (`DefensePipeline.infer_arbitrated`):** Because the compute-saving mode fails whenever EPS-AD misses an attack, the arbitrated mode purifies unflagged inputs once and checks for disagreement with the raw label. If they disagree, it runs two more purifications and overturns the raw prediction only under 3-of-3 unanimity. As verified in Section 4.4, when the first purification contradicts the raw label, clean images rarely reach 3-of-3 unanimity (`26.2%`), whereas EPS-AD-missed C&W examples strongly do (`73.8%`, with `96.8%` accuracy when unanimous). We also evaluate a looser 2-of-3 rule (`arbitrated_two_agree`) in offline replay.

---

## 4. Evaluation Methodology, Results, Limitations, and Conclusions

### 4.1 Evaluation Protocol and Result Batches
Because diffusion purification and EPS-AD are stochastic, identical configurations exhibit small sampling variance across separate runs. To prevent mixing runs, **no table combines results from different batches**:
- **Batch A (Nov 18, 2026 — five-variant baseline comparison):** `results/final/evaluation.json`, `results/final/adaptive.json`, `results/final/latency.json`, and `results/preliminary/squeezer-ablations.json`. Covers `none`, `max`, `fusion`, `epsad`, and `always` with single-run purification.
- **Batch B (Nov 27–28, 2026 — paired single, 3-vote, and arbitrated comparisons):** `results/validation/vote-val1000.json` and seven test-set files under `results/final/`: `vote-test.json`, `vote-cw.json`, `vote-arbitrated-replay.json`, `latency-single.json`, `latency-vote3.json`, `vote-adaptive.json`, and `vote-gate.json`. Because Batch A established that squeezing detectors miss most attacks, Batch B focuses on EPS-AD and compares single-run, voting, and arbitrated modes on identical inputs using paired bootstrap 95% confidence intervals (4,000 draws).

**Attack protocol:**
- **Transfer attacks:** FGSM (`4/255`, `8/255`) and 20-step PGD (random start, step size $\epsilon/8$, `4/255`, `8/255`) crafted against the undefended classifier on all 10,000 test images; untargeted C&W $L_2$ (3 binary-search steps × 100 Adam steps, `lr=0.01`, initial constant `0.1`, confidence `0`) on a fixed 1,000-image test subset (`seed=2027`).
- **White-box adaptive attacks:** Fixed 1,000-image test subset (`seed=2326`), $L_\infty = 8/255$, 100 steps, step size `0.007`, random start. The CLI `adaptive-attack` command (and `scripts/vote_adaptive.py`) runs **four** base attacks: `evade_epsad` (exact diffusion-gradient Selective PGD), `evade_max` and `evade_fusion` (BPDA Selective PGD), and `purify` (10-sample EOT-PGD through a 10-step differentiable FreqPure surrogate, evaluated on the full 100-step purifier). The **fifth** attack, **`evade_gate`** (`selective_pgd_gate_evasion`—jointly optimizing raw and EOT-surrogate cross-entropy until the raw label is wrong and at most `30%` of EOT samples remain correct, then minimizing the EPS-AD score), is executed exclusively via `scripts/vote_gate_attack.py` on the same 1,000 images and merged with the four base attacks. An image counts as defended only if it survives every attack (per-image worst case).
- **Hardware and software:** One NVIDIA GeForce RTX 5090, PyTorch `2.13.0+cu130`. All timings synchronize CUDA and exclude warm-up and attack generation.

### 4.2 Design-Time Validation Ablations (Validation Split Only)
1. **Superseded autoencoder purifier** (`results/validation/autoencoder-30epoch-val1000.json`, 1,000 validation images): Always-on autoencoder purification reached only `68.5% / 55.5%` on FGSM 4/8 and `69.3% / 56.7%` on PGD 4/8 while cutting clean accuracy from `93.8%` to `80.5%`, motivating the switch to FreqPure.
2. **FreqPure reference ablation and 1-step vs. 10-step surrogate** (Table 1; 1,000 validation images for transfer, 256 for adaptive EOT-PGD; `results/validation/reference-ablation/*.json`):

| Reference mode | UNet calls / image | Clean purify + classify time | Clean | FGSM-8 | PGD-4 | PGD-8 | Adaptive, 1-step surrogate (256) | Adaptive, 10-step surrogate (256) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `per_step` (released) | 200 | 49.0 ms | 90.1% | 82.0% | 87.1% | 86.0% | 81.2% | 24.6% |
| `once` (deployed) | 101 | 24.6 ms | 89.7% | 81.3% | 86.9% | 86.1% | 84.0% | 31.6% |
| `eps` (shared EPS-AD levels) | 120 | 29.0 ms | 90.4% | 70.6% | 84.0% | 77.1% | 70.3% | — |

*Note: Raw classifier accuracy on this 1,000-image validation subset is `92.6%`.*

- **Why `once` halves cost without losing accuracy:** Across 16 independent reference draws per image on 256 validation images (`results/validation/reference-ablation/reference-variability.json`), the low-frequency band used by FreqPure (radius $\le 10$) has a mean-signal-to-draw-deviation energy ratio of **767.6**, versus **9.1** in the discarded high-frequency band. Although `22.7%` of low-band phases shift by more than $\delta = 0.3$ between draws, those shifts lie in low-energy components; PGD-8 perturbations shift the mean low-band reference by only `0.259` of the draw-to-draw deviation energy.
- **Why sharing EPS-AD noise levels (`eps`) fails:** Detection requires very light noise ($t = 0\ldots 19$) to preserve adversarial traces, whereas purification references require stronger noise ($t = 50$) to attenuate them. Reusing EPS-AD levels copies uncleaned perturbation signal back into purification, dropping validation PGD-8 accuracy by `9.0` points (`86.1% -> 77.1%`).
- **Methodological finding (1-step surrogates severely overstate robustness):** On the same 256 validation images, a 1-step surrogate leaves `81.2%–84.0%` accuracy on the 100-step purifier, whereas a 10-step surrogate drops the exact same 100-step purifier to `24.6%–31.6%`. All test-set adaptive runs therefore use 10-step surrogates.

### 4.3 Five-Variant Transfer and C&W Comparison (Nov 18, 2026 Baseline)

Table 2 reports test accuracy (%), detector flag rate, and detector AUROC from `results/final/evaluation.json` (single-run purification; 10,000 images for Clean/FGSM/PGD, 1,000 for C&W $L_2$):

| Condition | No defense | Max + purify | Fusion + purify | EPS-AD + purify | Always purify (1 run) | Oracle (diagnostic) |
|---|---:|---:|---:|---:|---:|---:|
| Clean (10,000) | **91.7** | 90.9 (FPR 4.8%) | 90.8 (FPR 5.0%) | 91.4 (FPR 5.1%) | 86.3 | 94.4 |
| FGSM 4/255 | 14.5 | 34.2 (22.2% / 0.771) | 47.5 (36.8% / 0.812) | 81.9 (100.0% / 1.000) | **82.0** | 82.1 |
| FGSM 8/255 | 8.3 | 22.8 (16.8% / 0.761) | 39.4 (37.2% / 0.814) | **76.4** (100.0% / 1.000) | 76.1 | 76.4 |
| PGD 4/255 | 0.0 | 53.5 (57.3% / 0.870) | 42.9 (45.0% / 0.849) | 82.6 (100.0% / 1.000) | **83.0** | 83.0 |
| PGD 8/255 | 0.0 | 40.1 (43.0% / 0.785) | 25.0 (26.4% / 0.756) | 80.0 (100.0% / 1.000) | **80.3** | 80.3 |
| C&W $L_2$ (1,000) | 0.0 | 3.5 (4.1%) | 11.0 (12.7%) | 54.1 (56.8%) | **85.3** | 85.3 |

*Note: Parentheses show flagged fraction (FPR on Clean) and `detector_auroc`. C&W succeeded on all 914 initially correct subset images with mean $L_2$ distortion `0.145` (median `0.136`). On Clean, single-run purification harmed `811` raw-correct images while rescuing `266` raw-wrong images. On the 9,171 undefended-clean-correct test images, PGD-8 attack success rate (ASR) is `100.0%` (`none`), `56.6%` (`max`), `72.9%` (`fusion`), `14.5%` (`epsad`), and `14.3%` (`always`).*

- **Learned fusion does not consistently beat the `max` rule:** Although `fusion` beats `max` on FGSM and C&W, it loses substantially on PGD (PGD-8 `25.0%` vs. `40.1%`), reflecting poor generalization beyond its `4/255` training attacks. Our detector-only squeezer ablation (`results/preliminary/squeezer-ablations.json`, 1,000 test images) confirms that **JPEG quality 50 is the most informative squeezer and 4-bit quantization the least**: dropping JPEG lowers PGD-8 detection from `28.4%` to `13.9%` for `fusion` (AUROC `0.773 -> 0.657`) and from `44.6%` to `24.2%` for `max` (AUROC `0.797 -> 0.668`), whereas dropping 4-bit quantization leaves `max` PGD-8 unchanged (`44.6%`, AUROC `0.799`).
- **Strong detection pays off on transfer FGSM/PGD, but fails on unseen C&W:** EPS-AD detects `100.0%` of transfer FGSM/PGD inputs, matching always-on purification and the Oracle bound while preserving `91.4%` clean accuracy. On unseen C&W $L_2$, however, `43.2%` of attacks slip past EPS-AD unpurified, dropping accuracy to `54.1%` vs. `85.3%` for always-on purification.

### 4.4 Paired Multi-Run Voting and Arbitrated Mode Evaluation (Nov 27–28, 2026)

Validation runs over 7 purifications per image (`results/validation/vote-val1000.json`, 1,000 images) established that `hard_vote_3` yields `+1.3` to `+1.8` points over single-run purification across FGSM/PGD with diminishing returns at 5 and 7 runs (e.g., PGD-8: `single 85.1% -> hard_vote_3 86.8% -> hard_vote_5 87.5% -> hard_vote_7 87.9%`), motivating 3-run voting for test evaluation.

Table 3 summarizes matched test-set comparisons averaged over cyclic 3-run windows of 5 saved purifications (`results/final/vote-test.json`, `results/final/vote-cw.json`, `results/final/vote-arbitrated-replay.json`):

| Condition (N) | Raw classifier | Always (1 run) | Always (3-vote) | Compute-saving (EPS-AD + 3-vote) | Arbitrated (3-of-3) | 2-of-3 variant | 3-vote gain over 1 run [95% CI] (Always) | Arbitrated minus Compute-saving [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean (10,000) | 91.7% | 86.4% | 88.2% | **91.5%** | 91.0% | 89.2% | +1.8 [+1.6, +2.0] | -0.6 [-0.9, -0.3] |
| FGSM 4/255 (10,000) | 14.5% | 81.8% | 83.6% | 83.6% | 83.6% | 83.6% | +1.8 [+1.6, +2.0] | 0.0 [0.0, 0.0] |
| FGSM 8/255 (10,000) | 8.3% | 76.0% | 78.0% | 78.0% | 78.0% | 78.0% | +2.1 [+1.9, +2.3] | 0.0 [0.0, 0.0] |
| PGD 4/255 (10,000) | 0.0% | 82.8% | 84.6% | 84.6% | 84.6% | 84.6% | +1.8 [+1.6, +2.0] | 0.0 [0.0, 0.0] |
| PGD 8/255 (10,000) | 0.0% | 80.1% | 81.9% | 81.9% | 81.9% | 81.9% | +1.8 [+1.6, +1.9] | 0.0 [0.0, 0.0] |
| C&W $L_2$ (1,000) | 0.0% | 85.8% | 87.5% | 56.5% | **80.8%** | 85.3% | +1.6 [+1.1, +2.2] | **+24.3 [+21.9, +26.9]** |

*Note: EPS-AD flag rates in this batch are `5.6%` (Clean), `100.0%` (FGSM/PGD), and `58.2%` (C&W). Relative to single-run always-on purification, the arbitrated mode gains `+4.6` points on Clean (95% CI `[+4.2, +4.9]`) and trails by `-5.0` points on C&W (95% CI `[-5.9, -4.1]`). Five-run and soft voting add only `0.2–0.8` additional points on `vote-test.json` (e.g., PGD-8 `hard_vote_5 = 82.5%`, `soft_vote_3 = 82.1%`), and the first two runs already agree on `82.2%–88.0%` of images.*

**Purification consistency and UNet call estimates** (Table 4; `results/final/vote-arbitrated-replay.json`):

| Condition | Unflagged contradictions (images / window) | 3-of-3 unanimous fraction | Accuracy when unanimous | Arbitrated mean purifications / image | Estimated UNet calls / image: Compute-saving / Always-1 / Arbitrated / Always-3 |
|---|---:|---:|---:|---:|---:|
| Clean (unflagged) | 11.5% (1,154.8) | **26.2%** | 36.0% | 1.34 | 37.0 / 101 / **155.7** / 303 |
| C&W $L_2$ (unflagged) | 34.0% (340.0) | **73.8%** | **96.8%** | 2.84 | 196.3 / 101 / **307.2** / 303 |
| PGD 8/255 (all images)* | 85.7% (8,567.4)* | 83.3% | 98.6% | 3.00 | 323.0 / 101 / **323.0** / 303 |

*\*Because EPS-AD flags 100% of PGD-8 inputs, the unflagged subset is empty and `all_images` figures are shown for reference. On all Clean images, contradiction unanimity is `26.2%` (`raw_was_correct = 65.2%`); on all C&W images, unanimity is `87.0%` (`correct_when_unanimous = 98.9%`). UNet estimates use `20` calls for EPS-AD plus `101` per purification (**call-count estimates, not measured timings**).*

- **Rule sensitivity and compute trade-off:** Relaxing unanimity to 2-of-3 (`arbitrated_two_agree`) lifts C&W from `80.8%` to `85.3%` but drops Clean from `91.0%` to `89.2%`. Requiring 3-of-3 unanimity preserves clean accuracy (`-0.6` points vs. compute-saving) while recovering `+24.3` points on C&W—at the cost of spending **more compute than single-run always-on purification** even on clean traffic (`155.7` vs. `101` estimated UNet calls).

### 4.5 Serving Cost and Throughput Benchmark

Table 5 compares matched Nov 27–28 single-run (`results/final/latency-single.json`) and 3-vote (`results/final/latency-vote3.json`) stream latency (`ms/image`, lower is better) across 1,024 test images (`seed=2426`, batch size 64, mixed with transfer PGD-8):

| Attacked traffic | Always (1 run) | Always (3-vote) | EPS-AD per-batch (1 run) | EPS-AD queued (1 run) | EPS-AD per-batch (3-vote) | **EPS-AD queued (3-vote)** | Max queued (3-vote) | Fusion queued (3-vote) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0%** | **28.6** | 80.7 | 21.3 | 7.1 | 21.9 | **9.9** | 2.8 | 3.9 |
| **5%** | 30.2 | 80.6 | 22.4 | 8.5 | 23.4 | **13.1** | 4.3 | 4.9 |
| **10%** | **28.5** | 80.0 | 22.5 | 10.3 | 23.9 | **17.5** | 6.4 | 6.3 |
| **25%** | **28.5** | 79.2 | 22.9 | 13.9 | 30.7 | **28.1** | 11.3 | 7.6 |
| **50%** | 28.6 | 79.2 | 25.0 | 20.8 | 45.5 | 47.0 | 18.3 | 13.0 |
| **75%** | 28.7 | 79.2 | 28.7 | 28.2 | 63.8 | 66.2 | 27.3 | 17.5 |
| **100%** | 28.6 | 79.2 | 34.1 | 34.7 | 84.8 | 84.8 | 34.7 | 21.5 |

*Note: The Nov 18 single-run benchmark (`results/final/latency.json`) shows identical behavior (`always`: `29.0 / 29.0 / 28.9 ms` at 0% / 10% / 25%; `epsad.queued`: `7.5 / 10.7 / 14.1 ms`, `3.9×` faster at 0% and `2.7×` faster at 10%). Note also a correction to the Nov 18 progress report: at 100% attacked traffic, EPS-AD flags every image, so the `1.4`-point gap noted earlier between `queued` (`78.8%`) and `always` (`80.2%`) in `latency.json`—where `epsad.per_batch` scored `81.0%`—reflects **no genuine accuracy difference, only stochastic purification variance**.*

- **Cross-batch queueing is essential:** Without queueing, purifying ~3 false positives per batch of 64 still costs `21.3–21.9 ms/image` at 0% attack traffic. With cross-batch queueing, **EPS-AD queued + 3-vote** runs in **`9.9 / 17.5 / 28.1 ms/image`** at 0% / 10% / 25% attack traffic—faster than or matching single-run always-on purification (`28.6 / 28.5 / 28.5 ms/image`) and `2.8×–8.2×` faster than always-on 3-vote (`79.2–80.7 ms/image`). Above ~25% attack traffic (or ~75% for single-run routing), detection overhead plus 3× purification makes selective routing slower than single-run always-on purification.
- **Batch-size-1 latency** (`latency-single.json` / `latency-vote3.json`, mean / median / p95 over 100 images): `none` takes `1.5 / 1.4 / 1.5 ms`. Single-run `always` takes `1,102 / 1,101 / 1,120 ms` on Clean, whereas `epsad` drops to `266 / 199 / 1,282 ms` on Clean (~`0.2 s` for 20-step EPS-AD detection alone, with p95 reflecting the 5% false positives) and rises to `1,291 ms` mean on PGD-8. Notably, batch-1 `always` with parallel 3-run voting (`1,138 ms` mean) costs nearly the same as a single run (`1,102 ms`) because RTX 5090 latency at batch size 1–3 is dominated by kernel launch overhead.

### 4.6 White-Box Adaptive Attacks

1. **Five-variant four-attack baseline (Nov 18, 2026; `results/final/adaptive.json`, 1,000 test images, single run):**
   - Worst-case accuracy over the four attacks: **`none 0.0%`**, **`max 0.0%`**, **`fusion 0.0%`**, **`epsad 4.7%`** (`evade_epsad` alone `15.2%`: Selective PGD found misclassified-and-undetected candidates for `97.4%` of images during search, while EPS-AD randomness re-flagged `17.0%` at evaluation), and **`always 23.8%`** (`purify` alone `23.9%`).
   - Evasion transfers weakly across detector families: `evade_max` and `evade_fusion` break their target detector to `0.0%` but are `100.0%` flagged by EPS-AD; conversely, `evade_epsad` is still flagged by `max` (`34.1%`) and `fusion` (`56.8%`).

2. **Multi-run voting does not help under white-box attacks (Nov 27–28, 2026; `results/final/vote-adaptive.json`, 1,000 test images, 5 saved runs):**
   - On `purify`, always-on accuracy moves from `23.1%` (single run) to `22.5%` (`hard_vote_3`: `-0.6` points, 95% CI `[-1.2, 0.0]`) and `22.2%` (`hard_vote_5`: `-0.9` points, 95% CI `[-1.9, +0.1]`). Four-attack worst-case accuracy moves from `23.0%` to `22.5%` for always-on (`-0.5` points, `[-1.1, +0.1]`) and from `4.1%` to `3.9%` for EPS-AD routing (`-0.2` points, `[-0.4, +0.1]`). Because EOT already optimizes against the purifier's expected output—and detector-evasion candidates never reach the purifier—voting cannot recover robustness.

3. **Five-attack evaluation including `evade_gate` (Table 6; Nov 28, 2026; `results/final/vote-gate.json`, 1,000 test images):**

| Mode | Clean | `evade_epsad` | `evade_max` | `evade_fusion` | `purify` | **`evade_gate`** | Worst of 4 | **Worst of 5** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always purify, 1 run (replay) | 86.8% | 85.1% | 85.5% | 84.9% | 23.1% | **55.9%** | 23.0% | **20.8%** |
| Always purify, 3-vote (replay) | 88.2% | 86.9% | 87.8% | 86.4% | 22.5% | 57.4% | 22.5% | 21.7% |
| Compute-saving, 3-vote (replay) | 91.8% | 13.5% | 87.8% | 86.4% | 22.5% | **36.4%** | 3.9% | **3.8%** |
| **Arbitrated mode (replay)** | **91.7%** | **78.1%** | 87.8% | 86.4% | 22.5% | **45.0%** | 22.4% | **21.4%** |
| Arbitrated mode (end-to-end 1 run) | 91.5% | 78.4% | 86.6% | 87.1% | 23.9% | 44.4% | 23.9% | 22.4% |

*Note: In the live end-to-end run (`DefensePipeline.infer_arbitrated`), mean purifications spent per image are `1.33` (Clean), `2.84` (`evade_epsad`), `3.00` (`evade_max`, `evade_fusion`, `purify`), and `2.64` (`evade_gate`). During search, `evade_gate` found a raw-misclassified and undetected state on `60.3%` of images (mean surrogate fraction still correct at the kept step: `42.7%`); at evaluation, EPS-AD flagged `49.8%` of `evade_gate` candidates and raw accuracy was `0.0%`.*

- **Paired significance analysis (`vote-gate.json`, `replay_differences`):**
  - On five-attack worst-case accuracy, the arbitrated mode beats the compute-saving mode by **`+17.6` points** (95% CI `[+15.4, +19.8]`), largely closing the `evade_epsad` bypass (`13.5% -> 78.1%`). Relative to single-run always-on purification, however, the `+0.6`-point difference is not statistically significant (95% CI `[-0.04, +1.20]`) and remains slightly below always-on 3-vote (`21.7%`).
  - **On its dedicated attack `evade_gate`, the arbitrated mode clearly trails always-on purification:** while it outperforms the compute-saving mode by `+8.6` points (`[+7.2, +10.1]`), it falls **`-10.9` percentage points below single-run always-on purification** (`45.0%` vs. `55.9%`, 95% CI `[-12.2, -9.6]`). Overall five-attack worst-case accuracy stays tied only because `purify` already depresses both defenses to the `22%–23%` floor.

### 4.7 Summary of Negative Results
To present an honest account, we highlight six negative findings from our experiments:
1. **Learned `fusion` does not consistently outperform the original `max` rule:** It underperforms `max` on PGD (`25.0%` vs. `40.1%` at 8/255), and both squeezing detectors are too weak overall.
2. **Sharing EPS-AD noise levels as the FreqPure reference (`eps`) fails:** Conflicting noise requirements drop validation PGD-8 accuracy by `9.0` points (`86.1% -> 77.1%`).
3. **The compute-saving mode fails under unseen and detector-evasion attacks:** Accuracy drops to `56.5%` on C&W $L_2$ and `3.8%` worst-case across the five white-box attacks.
4. **Multi-run voting does not help under white-box adaptive attacks:** Accuracy on `purify` slightly decreases (`23.1% -> 22.5%`).
5. **The arbitrated mode does not save compute and trails always-on purification by ~11 points on `evade_gate`:** Clean inputs require an estimated `155.7` UNet calls (vs. `101` for single-run always-on), and `evade_gate` accuracy is `45.0%` vs. `55.9%`.
6. **One-step surrogates severely overstate diffusion-purification robustness:** Validation accuracy falls from `84.0%` (1-step surrogate) to `31.6%` (10-step surrogate) on the same 100-step purifier.

### 4.8 Limitations
1. **No robustness proof:** All white-box results—including those for the arbitrated mode—hold only for the five specific attacks tested and are empirical upper bounds, not certified lower bounds.
2. **No measured serving latency for the arbitrated mode:** Compute cost for `infer_arbitrated` is estimated from mean purification counts and UNet call counts (`20 + 101 × mean_purifications`), not benchmarked in a live queued serving loop.
3. **Single dataset, seed, and classifier:** Results are limited to CIFAR-10, one train/validation split seed (`2026`), and one frozen clean-trained ResNet-18.
4. **No joint cross-family evasion attack:** We did not evaluate a combined attack attempting to evade Feature Squeezing and EPS-AD simultaneously.
5. **No per-image tail latency for queued serving:** Our queued benchmark measures average stream throughput (`ms/image`), not the waiting tail latency (p95/p99) experienced by queued images waiting for a full batch of 64.
6. **Implementation differences from prior releases:** FreqPure uses the public `google/ddpm-cifar10-32` UNet and implements the paper's $\pm 0.3$ rad phase projection rather than the released code's exact phase overwrite; all attacks are native PyTorch implementations rather than ART.

### 4.9 Conclusions and Operating-Point Trade-Offs
Answering our research question directly: **detection gains translate into useful system performance only within the threat model the detector covers and at low attacked-traffic fractions; under unseen attacks or white-box adaptation, selective routing provides no robustness advantage and introduces a bypass vulnerability.** No single mode dominates across all axes:

| Mode | Clean (10k) | PGD-8 transfer (10k) | C&W (1k) | Worst of 5 white-box (1k) | `evade_gate` (1k) | Cost (0% / 25% attack traffic or UNet estimate) | Best-fit regime |
|---|---:|---:|---:|---:|---:|---|---|
| No defense | **91.7%** | 0.0% | 0.0% | 0.0% | 0.0% | 0.04 ms | Benign traffic only |
| Compute-saving (queued + 3-vote) | **91.5%** | **81.9%** | 56.5% | 3.8% | 36.4% | **Measured 9.9 / 28.1 ms** (37.0 Clean UNet calls) | Low attack traffic ($\le 25\%$), known transfer threat model |
| Arbitrated (`infer_arbitrated`) | 91.0% | **81.9%** | 80.8% | 21.4% | 45.0% | **Unmeasured latency** (est. 155.7 Clean UNet calls) | High compute budget; clean accuracy + unseen-attack recovery |
| Always purify (1 run) | 86.4% | 80.1% | **85.8%** | 20.8% | **55.9%** | Measured 28.6 / 28.5 ms (fixed 101 UNet calls) | High attack traffic ($> 25\%–75\%$) or white-box bypass risk |

*Note: Every figure in this summary table comes from the matched Nov 27–28 evaluation batch (`results/final/vote-test.json`, `vote-arbitrated-replay.json`, `vote-gate.json`, `latency-single.json`, `latency-vote3.json`).*

---

## 5. Commands to Reproduce Main Results

Use Python 3.10 or newer. The tests and the CPU recomputation in step 3 need no GPU; every other step needs a CUDA GPU. The trained weights and the saved per-run outputs of the voting experiments are attached to the [`final-checkpoints` release](https://github.com/yyifan-Onyen/adversarial-image-defense/releases/tag/final-checkpoints); the diffusion model is the public `google/ddpm-cifar10-32` checkpoint. The default seed `2026` splits the 50,000 training images into 45,000 training and 5,000 validation images, and the official test set is used only for final evaluation.

Commands are written for bash (Git Bash on Windows). In PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and call `curl.exe` instead of `curl`. Steps 1 to 4 were checked end to end in an empty directory on Windows with an RTX 5090.

### 5.1 Set up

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

### 5.2 Download the trained weights and the diffusion model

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

### 5.3 Recompute the reported voting results without a GPU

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

### 5.4 Quick GPU check

```bash
python scripts/vote_runs.py --split test --examples 1000 --runs 3 \
  --conditions clean pgd_8_255 --output runs/vote/check.json
```

This takes about three minutes on an RTX 5090. The first GPU command also downloads CIFAR-10 through TorchVision into `data/`, which took half an hour in our test; `bash scripts/download_cifar10_parquet.sh data` fetches a pinned Hugging Face mirror instead. Expect about 91% for `clean` under EPS-AD routing, and about 80% with a single purification and 82% with a 3-vote for `pgd_8_255` under always-on purification.

### 5.5 Full experiments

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

`evaluate`, `adaptive-attack`, and `benchmark-latency` default to the once-reference FreqPure spec in [`configs/freqpure-ref-once.json`](../configs/freqpure-ref-once.json); [`configs/freqpure.json`](../configs/freqpure.json) is the released per-step reference, and [`configs/freqpure-ref-once-vote3.json`](../configs/freqpure-ref-once-vote3.json) purifies every routed image three times in parallel and takes the majority vote. `--device auto` selects CUDA, then Apple MPS, then CPU. Checkpoints, data, and run output are ignored by Git. Validation-split runs (`--split validation`) are for integration checks and model selection only.

---

## 6. External Code and Resources

### 6.1 Datasets and Pretrained Weights
- **CIFAR-10:** Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009; pinned Hugging Face mirror `uoft-cs/cifar10@0b2714987fa478483af9968de7c934580d0bb9a2`.
- **Pretrained Diffusion Model:** `google/ddpm-cifar10-32` (Ho et al., NeurIPS 2020), loaded via Hugging Face `diffusers` and kept frozen throughout all experiments.

### 6.2 Libraries, Reference Implementations, and AI Tool Disclosure
- **Software stack:** Python 3.10+, PyTorch `2.13.0+cu130`, TorchVision `0.28.0+cu130`, Hugging Face `diffusers`, `scikit-learn 1.9.1`, `numpy 2.5.2`, Pillow (CPU `libjpeg`), `tqdm`, and `pytest`.
- **No ART dependency:** Although the proposal referenced the Adversarial Robustness Toolbox (ART), all attacks and evaluation code were implemented directly in PyTorch without ART.
- **AI coding tools disclosure:** Our re-implementations of Feature Squeezing, EPS-AD (referencing `https://github.com/ZSHsh98/EPS-AD`), and FreqPure (referencing `https://github.com/GaozhengPei/FreqPure`), as well as the white-box adaptive evaluation components (including `evade_gate`), were written with the assistance of AI coding tools. Experimental design, ablation hypotheses, queueing and arbitration rules, verification, and interpretation were carried out by the team.

### 6.3 References
1. Xu, Evans, Qi. *Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks*. NDSS 2018.
2. Samangouei, Kabkab, Chellappa. *Defense-GAN: Protecting Classifiers Against Adversarial Attacks Using Generative Models*. ICLR 2018.
3. Goodfellow, Shlens, Szegedy. *Explaining and Harnessing Adversarial Examples*. ICLR 2015.
4. Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks*. ICLR 2018.
5. Carlini, Wagner. *Towards Evaluating the Robustness of Neural Networks*. IEEE S&P 2017.
6. Athalye, Carlini, Wagner. *Obfuscated Gradients Give a False Sense of Security*. ICML 2018.
7. Tramer et al. *On Adaptive Attacks to Adversarial Example Defenses*. NeurIPS 2020.
8. He et al. *Deep Residual Learning for Image Recognition*. CVPR 2016.
9. Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020.
10. Bryniarski et al. *Evading Adversarial Example Detectors Using Orthogonal Projected Gradient Descent*. ICLR 2022.
11. Zhang et al. *Detecting Adversarial Data by Probing Multiple Perturbations Using Expected Perturbation Score (EPS-AD)*. ICML 2023.
12. Lee, Kim. *Robust Evaluation of Diffusion-Based Adversarial Purification*. ICCV 2023.
13. Pei et al. *FreqPure: Frequency-Guided Diffusion Purification for Adversarial Robustness*. ICML 2025.

---

## 7. Team Member Contributions

| Member | Contributions |
|---|---|
| **Ruqing Liu** | Re-implementation of EPS-AD and FreqPure; once-computed reference optimization and reference/variability ablations; four base white-box adaptive attacks; serving-cost latency benchmark and cross-batch queueing; full test-set final evaluations; multi-run voting, arbitrated mode (`infer_arbitrated`), fifth gate-aware attack (`evade_gate`), and offline replay; end-to-end reproduction workflow and final checkpoint release. |
| **Yifan Zhou** | Repository setup; initial end-to-end pipeline (data pipeline, ResNet-18 classifier training, FGSM/PGD/C&W attacks, Feature Squeezing `max` and learned `fusion` detectors, initial autoencoder purifier, evaluation harness, CLI, and unit tests); squeezer ablation; experimental protocol and progress report; preliminary checkpoint release. |
| **Xinliang Li** | Project proposal and initial team task coordination; independent reproduction of reported results from scratch on a separate machine following the README (recording results and issues encountered); offline demonstration page illustrating an adversarial example, three independent purification runs, majority voting, and arbitrated-mode output; numerical verification of the final report against result JSON files. |
