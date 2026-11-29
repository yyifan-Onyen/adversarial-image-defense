"""Do votes over repeated FreqPure runs hold up under the white-box adaptive attacks?

Builds the candidates of ``adaptive-attack`` (same test subset, L-infinity
budget, steps, EOT samples and ten-step FreqPure surrogate) and classifies
every candidate after ``--runs`` independent purifications. A single
purification and a K-vote are therefore compared on identical adversarial
images, per attack and in the worst case over attacks (an image counts only if
it survives every attack), for always-on purification and for EPS-AD routing.

The attacks are unchanged. ``purify`` already averages its gradient over EOT
samples of the purifier's noise, so it targets the expected prediction that a
vote approximates. The ``evade_*`` attacks route around the purifier, where a
vote has nothing to act on; EPS-AD flags are drawn once per candidate, as in
``adaptive-attack``.

Generating the candidates takes hours, so every batch is seeded on its own and
written to ``<output>.parts/``: rerunning the same command resumes after the
last finished batch. The adversarial images are kept in
``<output>.candidates.npz`` so later defenses can be scored without repeating
the attacks. Nothing is timed.

Usage (from the repository root):
    python scripts/vote_adaptive.py
    python scripts/vote_adaptive.py --analyze runs/vote/vote-adaptive.npz
"""

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np

from vote_runs import hard_vote, paired_interval, soft_vote, summarize, windows

ATTACKS = ("evade_epsad", "evade_max", "evade_fusion", "purify")
CONDITIONS = ("clean",) + ATTACKS


def worst_case(samples, seed: int = 0) -> dict:
    """Accuracy when an image must survive every attack, single run against votes."""
    labels = samples["labels"]
    logits = {a: samples[f"{a}/purified_logits"].astype(np.float64) for a in ATTACKS}
    raw = {a: samples[f"{a}/raw_logits"].argmax(-1) == labels for a in ATTACKS}
    runs = next(iter(logits.values())).shape[1]
    rng = np.random.default_rng(seed)
    routes = {"always": {a: np.ones(len(labels), dtype=bool) for a in ATTACKS},
              "epsad_routed": {a: samples[f"{a}/epsad_flags"].astype(bool) for a in ATTACKS}}
    out = {}
    for route, flags in routes.items():
        def survives(correct_by_attack):                 # correct_by_attack[a]: (N,) bool
            return np.logical_and.reduce([np.where(flags[a], correct_by_attack[a], raw[a]) for a in ATTACKS])

        single = np.mean([survives({a: logits[a][:, r].argmax(-1) == labels for a in ATTACKS})
                          for r in range(runs)], axis=0)
        entry = {"single": {"accuracy": float(single.mean())}}
        for kind, vote, sizes in (("hard", hard_vote, range(3, runs + 1, 2)),
                                  ("soft", soft_vote, range(2, runs + 1))):
            for k in sizes:
                voted = np.mean([survives({a: vote(logits[a][:, w]) == labels for a in ATTACKS})
                                 for w in windows(runs, k)], axis=0)
                entry[f"{kind}_vote_{k}"] = {
                    "accuracy": float(voted.mean()),
                    "gain_over_single_points": float(100 * (voted - single).mean()),
                    "gain_95_interval_points": [100 * v for v in paired_interval(voted - single, rng)],
                }
        out[route] = entry
    return out


def analyze(samples_path: Path, protocol: dict | None = None) -> dict:
    samples = np.load(samples_path, allow_pickle=False)
    labels = samples["labels"]
    conditions = {c: summarize(samples[f"{c}/purified_logits"], samples[f"{c}/raw_logits"], labels,
                               samples[f"{c}/epsad_flags"]) for c in CONDITIONS}
    report = {"protocol": protocol or {"analyzed_from": str(samples_path)}, "conditions": conditions,
              "worst_case_over_attacks": worst_case(samples)}
    for name in ("epsad", "max", "fusion"):
        key = f"evade_{name}/found"
        if key in samples.files:
            report.setdefault("evade_found_misclassified_and_undetected_during_search", {})[name] = float(
                samples[key].mean())
    return report


def print_table(report: dict) -> None:
    def cells(entry):
        keys = [k for k in entry if k != "single"]
        out = [f"single {100 * entry['single']['accuracy']:.1f}"]
        for k in keys:
            low, high = entry[k]["gain_95_interval_points"]
            out.append(f"{k} {100 * entry[k]['accuracy']:.1f} "
                       f"({entry[k]['gain_over_single_points']:+.1f} [{low:+.1f},{high:+.1f}])")
        return " | ".join(out)

    for route in ("always", "epsad_routed"):
        print(f"\n{route}: accuracy %, gain over a single run in points [95% interval]")
        for name, condition in report["conditions"].items():
            print(f"  {name:13s} {cells(condition[route])}")
        print(f"  {'WORST CASE':13s} {cells(report['worst_case_over_attacks'][route])}")
    print("\nEPS-AD flagged:", {name: round(c["epsad_flagged_fraction"], 3)
                               for name, c in report["conditions"].items()})


def collect(args, path: Path) -> dict:
    import torch

    from aidefense.adaptive import SqueezingScore, pgd_eot_through_purifier, selective_pgd_evasion
    from aidefense.data import cifar10_datasets, loader, resolve_device, seed_everything
    from aidefense.detector import Detector
    from aidefense.epsad import load_epsad
    from aidefense.evaluation import fixed_subset
    from aidefense.freqpure import FreqPure, load_freqpure
    from aidefense.training import load_classifier
    from vote_runs import purified_run_logits

    device = resolve_device(args.device)
    seed_everything(args.seed)
    _, validation, test = cifar10_datasets(args.data_dir, args.seed, augment=False, download=True)
    # Same subset rule as ``adaptive-attack``.
    dataset = fixed_subset(validation if args.split == "validation" else test, args.examples, args.seed + 300)
    classifier = load_classifier(args.classifier, device)
    purifier = load_freqpure(args.purifier, device)
    epsad = load_epsad(args.epsad, device)
    detector = Detector.load(args.detector)
    surrogate = FreqPure(purifier.eps_model, dataclasses.replace(
        purifier.config, num_denoising_steps=args.surrogate_steps, ensemble_runs=1)).to(device)
    detectors = {"epsad": epsad, "max": SqueezingScore(classifier, detector, "max"),
                 "fusion": SqueezingScore(classifier, detector, "fusion")}
    epsilon = args.epsilon / 255
    copies_per_pass = max(1, args.max_batch // args.batch_size)
    protocol = {
        "split": args.split, "examples": int(len(dataset)), "subset_seed": args.seed + 300, "seed": args.seed,
        "batch_seed": "seed + 1000 + batch index", "batch_size": args.batch_size,
        "threat_model": "white-box, L-infinity", "epsilon_linf": epsilon, "steps": args.steps,
        "step_size": args.step_size, "eot_samples_purify_attack": args.eot,
        "freqpure_surrogate_denoising_steps": args.surrogate_steps, "attacks": list(ATTACKS),
        "worst_case": "per image, over all attacks", "runs_per_candidate": args.runs,
        "epsad_flags": "one draw per candidate", "timing": "not measured",
        "vote_rule": "hard: majority, ties to mean softmax; soft: mean softmax; "
                     "each averaged over cyclic windows of the runs",
        "purifier": getattr(purifier, "spec", None), "epsad_detector": getattr(epsad, "spec", None),
    }

    parts = path.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    settings = parts / "settings.json"
    fingerprint = json.dumps(protocol, sort_keys=True)
    if settings.exists() and settings.read_text() != fingerprint:
        raise SystemExit(f"{parts} holds batches from different settings; use another --output or remove it")
    settings.write_text(fingerprint)

    batches = loader(dataset, args.batch_size, False, args.seed, 0)
    for index, (x, y) in enumerate(batches):
        part = parts / f"batch-{index:04d}.npz"
        if part.exists():
            print(f"batch {index + 1}/{len(batches)} already done", flush=True)
            continue
        torch.manual_seed(args.seed + 1000 + index)
        x, y = x.to(device), y.to(device)
        arrays = {"labels": y.cpu().numpy()}
        candidates = {"clean": x}
        for name, score in detectors.items():
            candidates[f"evade_{name}"], found = selective_pgd_evasion(
                classifier, score, x, y, epsilon, args.steps, args.step_size)
            arrays[f"evade_{name}/found"] = found.cpu().numpy()
        candidates["purify"] = pgd_eot_through_purifier(
            classifier, surrogate, x, y, epsilon, args.steps, args.step_size, args.eot)
        for condition in CONDITIONS:
            inputs = candidates[condition]
            with torch.no_grad():
                flags, scores = epsad.flags(inputs)
                arrays[f"{condition}/raw_logits"] = classifier(inputs).float().cpu().numpy()
            arrays[f"{condition}/epsad_flags"] = flags.cpu().numpy()
            arrays[f"{condition}/epsad_scores"] = scores.double().cpu().numpy()
            arrays[f"{condition}/purified_logits"] = purified_run_logits(
                classifier, purifier, inputs, args.runs, copies_per_pass).cpu().numpy()
            if condition != "clean":
                arrays[f"{condition}/candidates"] = inputs.float().cpu().numpy()
        temporary = part.with_name(part.name + ".tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, part)
        print(f"batch {index + 1}/{len(batches)} done", flush=True)

    merged = {}
    for index in range(len(batches)):
        with np.load(parts / f"batch-{index:04d}.npz", allow_pickle=False) as part:
            for key in part.files:
                merged.setdefault(key, []).append(part[key])
    merged = {key: np.concatenate(value) for key, value in merged.items()}
    np.savez_compressed(path.with_suffix(".candidates.npz"), labels=merged["labels"],
                        **{k: v for k, v in merged.items() if k.endswith("/candidates")})
    np.savez_compressed(path.with_suffix(".npz"),
                        **{k: v for k, v in merged.items() if not k.endswith("/candidates")})
    return protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--classifier", default="checkpoints/classifier.pt")
    parser.add_argument("--purifier", default="configs/freqpure-ref-once.json")
    parser.add_argument("--detector", default="checkpoints/detector.json")
    parser.add_argument("--epsad", default="checkpoints/epsad.pt")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--examples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=125)
    parser.add_argument("--epsilon", type=float, default=8.0, help="L-infinity budget in units of 1/255")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--step-size", type=float, default=0.007)
    parser.add_argument("--eot", type=int, default=10)
    parser.add_argument("--surrogate-steps", type=int, default=10)
    parser.add_argument("--runs", type=int, default=5, help="independent purifications per candidate")
    parser.add_argument("--max-batch", type=int, default=192,
                        help="largest purifier batch when scoring; copies are purified together up to this size")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="runs/vote/vote-adaptive.json")
    parser.add_argument("--analyze", default=None, metavar="NPZ",
                        help="recompute the report from saved per-run logits instead of running the attacks")
    args = parser.parse_args(argv)
    if min(args.runs, args.batch_size, args.max_batch, args.examples, args.steps, args.eot) < 1:
        parser.error("counts must be positive")

    if args.analyze:
        path = Path(args.analyze).with_suffix(".json")
        report = analyze(Path(args.analyze))
    else:
        path = Path(args.output)
        protocol = collect(args, path)
        report = analyze(path.with_suffix(".npz"), protocol)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print_table(report)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
