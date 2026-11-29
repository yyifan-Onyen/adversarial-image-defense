"""Does voting over repeated FreqPure runs improve accuracy?

FreqPure is stochastic: two purifications of the same image can be classified
differently. This script purifies every input ``--runs`` times with independent
noise, stores the classifier logits of every run, and compares, on identical
inputs:

* a single purification (the deployed setting, ``ensemble_runs = 1``);
* a majority vote over K runs, ties broken by mean softmax probability (the
  rule in ``DefensePipeline.purified_logits``), for every odd K <= runs;
* a mean-softmax ("soft") vote over K runs, for every K <= runs, which also
  works for even K.

Each is reported for always-on purification and, when ``--epsad`` is given,
for EPS-AD routing (unflagged images keep the raw classifier's prediction).
It also reports how often the first two runs agree, which is the fraction of
images a 3-vote can stop early on without changing its output.

Accuracy only: nothing is timed. The copies of a batch are purified together
in chunks of at most ``--max-batch`` images; chunking changes speed, not the
result. Validation split by default; the per-run logits are saved next to the
JSON so other votes can be computed later with ``--analyze``.

``cw_l2`` uses the C&W settings of ``evaluate`` (100 steps, 3 binary-search
steps); with ``--split test --examples 1000 --subset-seed-offset 1`` it runs on
the same 1,000 test images as the final evaluation.

Usage (from the repository root):
    python scripts/vote_runs.py --runs 7
    python scripts/vote_runs.py --split test --examples 1000 --subset-seed-offset 1 \
        --conditions cw_l2 --runs 5 --output runs/vote/vote-cw.json
    python scripts/vote_runs.py --analyze runs/vote/vote-val1000.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np

CONDITIONS = {"clean": None, "fgsm_4_255": ("fgsm", 4 / 255), "fgsm_8_255": ("fgsm", 8 / 255),
              "pgd_4_255": ("pgd", 4 / 255), "pgd_8_255": ("pgd", 8 / 255), "cw_l2": ("cw_l2", None)}
DEFAULT_CONDITIONS = tuple(name for name in CONDITIONS if name != "cw_l2")


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(-1, keepdims=True)


def hard_vote(logits: np.ndarray) -> np.ndarray:
    """Majority vote over axis 1 of (N, K, C) logits; ties go to mean softmax."""
    classes = logits.shape[-1]
    votes = np.eye(classes)[logits.argmax(-1)].sum(1)
    return (votes + 0.5 * softmax(logits).mean(1)).argmax(-1)


def soft_vote(logits: np.ndarray) -> np.ndarray:
    return softmax(logits).mean(1).argmax(-1)


def windows(runs: int, k: int) -> list[list[int]]:
    """Every cyclic window of k consecutive runs, so each run is used equally."""
    return [[(start + offset) % runs for offset in range(k)] for start in range(runs if k < runs else 1)]


def paired_interval(per_image_gain: np.ndarray, rng: np.random.Generator, draws: int = 4000):
    n = len(per_image_gain)
    means = per_image_gain[rng.integers(0, n, size=(draws, n))].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize(logits: np.ndarray, raw_logits: np.ndarray, labels: np.ndarray,
              flags: np.ndarray | None, seed: int = 0) -> dict:
    """Score single-run, hard-vote and soft-vote predictions on (N, R, C) logits.

    Every vote of size K is averaged over the cyclic windows of K runs and
    compared with the mean single-run accuracy of the same runs; the 95%
    interval is a paired bootstrap over images.
    """
    logits = logits.astype(np.float64)
    n, runs, _ = logits.shape
    rng = np.random.default_rng(seed)
    raw_correct = raw_logits.argmax(-1) == labels
    single_correct = logits.argmax(-1) == labels[:, None]            # (N, R)
    routes = {"always": np.ones(n, dtype=bool)}
    if flags is not None:
        routes["epsad_routed"] = flags.astype(bool)

    def routed(correct, mask):                                       # per-image correctness in [0, 1]
        return np.where(mask, correct, raw_correct.astype(np.float64))

    out = {"examples": int(n), "runs": int(runs), "raw_accuracy": float(raw_correct.mean()),
           "single_run_accuracy_each": [float(v) for v in single_correct.mean(0)]}
    if flags is not None:
        out["epsad_flagged_fraction"] = float(flags.mean())
    if runs >= 2:
        agree = logits[:, 0].argmax(-1) == logits[:, 1].argmax(-1)
        out["first_two_runs_agree"] = float(agree.mean())
        out["expected_runs_for_early_stopped_3_vote"] = float(2 + (1 - agree.mean()))
        both = single_correct[:, 0] & single_correct[:, 1]
        neither = ~single_correct[:, 0] & ~single_correct[:, 1]
        out["first_two_runs"] = {"both_correct": float(both.mean()), "neither_correct": float(neither.mean()),
                                 "exactly_one_correct": float(1 - both.mean() - neither.mean())}
    for route, mask in routes.items():
        single = routed(single_correct.mean(1), mask)
        entry = {"single": {"accuracy": float(single.mean())}}
        for kind, vote, sizes in (("hard", hard_vote, range(3, runs + 1, 2)),
                                  ("soft", soft_vote, range(2, runs + 1))):
            for k in sizes:
                correct = np.mean([vote(logits[:, w]) == labels for w in windows(runs, k)], axis=0)
                voted = routed(correct, mask)
                entry[f"{kind}_vote_{k}"] = {
                    "accuracy": float(voted.mean()),
                    "gain_over_single_points": float(100 * (voted - single).mean()),
                    "gain_95_interval_points": [100 * v for v in paired_interval(voted - single, rng)],
                }
        out[route] = entry
    return out


def print_table(report: dict) -> None:
    for route in ("always", "epsad_routed"):
        if not any(route in c for c in report["conditions"].values()):
            continue
        keys = [k for k in next(iter(report["conditions"].values()))[route] if k != "single"]
        print(f"\n{route}: accuracy %, gain over a single run in points [95% interval]")
        for name, c in report["conditions"].items():
            cells = [f"single {100 * c[route]['single']['accuracy']:.1f}"]
            for k in keys:
                v = c[route][k]
                low, high = v["gain_95_interval_points"]
                cells.append(f"{k} {100 * v['accuracy']:.1f} ({v['gain_over_single_points']:+.1f} [{low:+.1f},{high:+.1f}])")
            print(f"  {name:11s} " + " | ".join(cells))
    print("\nfirst two runs agree (3-vote can stop early):",
          {name: round(c["first_two_runs_agree"], 3) for name, c in report["conditions"].items()
           if "first_two_runs_agree" in c})


def analyze(samples_path: Path, protocol: dict | None = None) -> dict:
    samples = np.load(samples_path, allow_pickle=False)
    names = sorted({key.split("/")[0] for key in samples.files})
    order = [name for name in CONDITIONS if name in names] + [name for name in names if name not in CONDITIONS]
    conditions = {}
    for name in order:
        flags = samples[f"{name}/epsad_flags"] if f"{name}/epsad_flags" in samples.files else None
        conditions[name] = summarize(samples[f"{name}/purified_logits"], samples[f"{name}/raw_logits"],
                                     samples[f"{name}/labels"], flags)
    return {"protocol": protocol or {"analyzed_from": str(samples_path)}, "conditions": conditions}


def purified_run_logits(classifier, purifier, inputs, runs: int, copies_per_pass: int):
    """Classifier logits of ``runs`` independent purifications, shape (N, runs, C)."""
    import torch

    per_run, remaining = [], runs
    with torch.no_grad():
        while remaining:
            copies = min(copies_per_pass, remaining)
            # Copies of one image are purified with independent noise.
            purified = purifier(inputs.repeat(copies, 1, 1, 1))
            per_run.append(classifier(purified).float().view(copies, len(inputs), -1))
            remaining -= copies
    return torch.cat(per_run).permute(1, 0, 2)


def collect(args) -> tuple[dict, dict]:
    import torch

    from aidefense.attacks import cw_l2, fgsm, pgd
    from aidefense.data import cifar10_datasets, loader, resolve_device, seed_everything
    from aidefense.evaluation import fixed_subset
    from aidefense.freqpure import load_freqpure
    from aidefense.training import load_classifier

    device = resolve_device(args.device)
    seed_everything(args.seed)
    _, validation, test = cifar10_datasets(args.data_dir, args.seed, augment=False, download=True)
    dataset = validation if args.split == "validation" else test
    # Same subset rule as ``evaluate`` so results line up with the earlier runs.
    subset_seed = args.seed + args.subset_seed_offset
    subset = fixed_subset(dataset, args.examples, subset_seed) if args.examples < len(dataset) else dataset
    classifier = load_classifier(args.classifier, device)
    purifier = load_freqpure(args.purifier, device)
    epsad = None
    if args.epsad:
        from aidefense.epsad import load_epsad
        epsad = load_epsad(args.epsad, device)
    copies_per_pass = max(1, args.max_batch // args.batch_size)

    samples = {name: {"labels": [], "raw_logits": [], "purified_logits": [], "epsad_flags": [], "epsad_scores": []}
               for name in args.conditions}
    batches = loader(subset, args.batch_size, False, args.seed, 0)
    for index, (x, y) in enumerate(batches):
        x, y = x.to(device), y.to(device)
        for name in args.conditions:
            spec = CONDITIONS[name]
            if spec is None:
                inputs = x
            elif spec[0] == "fgsm":
                inputs = fgsm(classifier, x, y, spec[1])
            elif spec[0] == "cw_l2":
                # Images the attack fails on keep their original pixels, as in ``evaluate``.
                inputs, _ = cw_l2(classifier, x, y, steps=args.cw_steps,
                                  binary_search_steps=args.cw_binary_search_steps)
            else:
                inputs = pgd(classifier, x, y, spec[1], steps=20, step_size=spec[1] / 8)
            store = samples[name]
            with torch.no_grad():
                store["labels"].append(y.cpu().numpy())
                store["raw_logits"].append(classifier(inputs).float().cpu().numpy())
                if epsad is not None:
                    flags, scores = epsad.flags(inputs)
                    store["epsad_flags"].append(flags.cpu().numpy())
                    store["epsad_scores"].append(scores.float().cpu().numpy())
            store["purified_logits"].append(
                purified_run_logits(classifier, purifier, inputs, args.runs, copies_per_pass).cpu().numpy())
        print(f"batch {index + 1}/{len(batches)} done", flush=True)

    arrays = {}
    for name, store in samples.items():
        arrays[f"{name}/labels"] = np.concatenate(store["labels"])
        arrays[f"{name}/raw_logits"] = np.concatenate(store["raw_logits"]).astype(np.float32)
        arrays[f"{name}/purified_logits"] = np.concatenate(store["purified_logits"]).astype(np.float32)
        if epsad is not None:
            arrays[f"{name}/epsad_flags"] = np.concatenate(store["epsad_flags"])
            arrays[f"{name}/epsad_scores"] = np.concatenate(store["epsad_scores"]).astype(np.float64)
    protocol = {
        "split": args.split, "examples": int(len(subset)), "subset_seed": subset_seed, "seed": args.seed,
        "runs_per_image": args.runs, "batch_size": args.batch_size, "copies_per_pass": copies_per_pass,
        "conditions": list(args.conditions), "attacks_target": "unprotected classifier (transfer)",
        "pgd": "20 steps, step epsilon / 8, random start",
        "cw_l2": {"steps": args.cw_steps, "binary_search_steps": args.cw_binary_search_steps,
                  "learning_rate": 0.01, "initial_const": 0.1, "confidence": 0.0},
        "device": str(device),
        "purifier": getattr(purifier, "spec", None), "epsad_detector": getattr(epsad, "spec", None),
        "timing": "not measured",
        "vote_rule": "hard: majority, ties to mean softmax; soft: mean softmax; "
                     "each averaged over cyclic windows of the runs",
    }
    return arrays, protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--classifier", default="checkpoints/classifier.pt")
    parser.add_argument("--purifier", default="configs/freqpure-ref-once.json")
    parser.add_argument("--epsad", default="checkpoints/epsad.pt", help="pass '' to skip EPS-AD routing")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--examples", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=7, help="independent purifications per image")
    parser.add_argument("--subset-seed-offset", type=int, default=0,
                        help="added to --seed for the image subset; 1 gives evaluate's C&W subset")
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--cw-steps", type=int, default=100)
    parser.add_argument("--cw-binary-search-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-batch", type=int, default=192,
                        help="largest purifier batch; copies of a batch are purified together up to this size")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="runs/vote/vote-val1000.json")
    parser.add_argument("--analyze", default=None, metavar="NPZ",
                        help="recompute the report from saved per-run logits instead of running the models")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.batch_size < 1 or args.max_batch < 1:
        parser.error("--runs, --batch-size and --max-batch must be positive")

    if args.analyze:
        report = analyze(Path(args.analyze))
        path = Path(args.analyze).with_suffix(".json")
    else:
        arrays, protocol = collect(args)
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        report = analyze(path.with_suffix(".npz"), protocol)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print_table(report)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
