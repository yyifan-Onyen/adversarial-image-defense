"""Does the arbitrated (high-coverage) mode survive an attack built against it?

``scripts/vote_adaptive.py`` scored four white-box attacks, none of which knew
about the arbitration gate. This script adds a fifth, ``evade_gate``
(``aidefense.adaptive.selective_pgd_gate_evasion``): the candidate must be
misclassified by the raw classifier, stay under the EPS-AD threshold, and stop
FreqPure from restoring the label, which is what the gate's unflagged path
needs to be fooled. It runs on the same images as ``vote_adaptive.py`` and
reuses that run's saved candidates and per-run logits, so all five attacks are
compared on identical images.

Two kinds of numbers are reported:

* replay: every mode (always-on purification with one run or a 3-vote, EPS-AD
  routing with a 3-vote, and the arbitrated mode) computed from five saved
  independent purifications per candidate, averaged over cyclic windows;
* end to end: ``DefensePipeline.infer_arbitrated`` run once on every candidate
  of all five attacks and on the clean images, i.e. the real code path with
  fresh noise.

The worst case counts an image only if it survives every attack. Each batch is
seeded on its own and written to ``<output>.parts/``; rerunning the same
command resumes after the last finished batch. Nothing is timed.

Usage (from the repository root, after ``scripts/vote_adaptive.py`` has finished):
    python scripts/vote_gate_attack.py
    python scripts/vote_gate_attack.py --analyze runs/vote/vote-gate.npz
"""

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np

from vote_runs import hard_vote, paired_interval

BASE_ATTACKS = ("evade_epsad", "evade_max", "evade_fusion", "purify")
NEW_ATTACK = "evade_gate"
ATTACKS = BASE_ATTACKS + (NEW_ATTACK,)
CONDITIONS = ("clean",) + ATTACKS
MODES = ("always_single", "always_vote3", "epsad_routed_vote3", "arbitrated")


def mode_correct(raw_logits, flags, logits, labels) -> dict:
    """Per-image correctness of every mode from three purification runs, shape (N, 3, C)."""
    raw = raw_logits.argmax(-1)
    purified = logits.argmax(-1)
    vote = hard_vote(logits)
    unanimous = (purified[:, 0] == purified[:, 1]) & (purified[:, 1] == purified[:, 2])
    overturn = (purified[:, 0] != raw) & unanimous
    arbitrated = np.where(flags, vote, np.where(overturn, purified[:, 0], raw))
    return {"always_single": purified[:, 0] == labels, "always_vote3": vote == labels,
            "epsad_routed_vote3": np.where(flags, vote, raw) == labels, "arbitrated": arbitrated == labels}


def replay(data: dict, labels) -> dict:
    """Mean correctness per mode and condition over the cyclic 3-run windows, plus worst cases."""
    runs = data["clean"]["purified_logits"].shape[1]
    windows = [[(start + offset) % runs for offset in range(3)] for start in range(runs)]
    per = {mode: {c: [] for c in CONDITIONS + ("worst_four", "worst_five")} for mode in MODES}
    for window in windows:
        correct = {c: mode_correct(d["raw_logits"], d["epsad_flags"].astype(bool),
                                   d["purified_logits"].astype(np.float64)[:, window], labels)
                   for c, d in data.items()}
        for mode in MODES:
            for c in CONDITIONS:
                per[mode][c].append(correct[c][mode])
            per[mode]["worst_four"].append(np.logical_and.reduce([correct[a][mode] for a in BASE_ATTACKS]))
            per[mode]["worst_five"].append(np.logical_and.reduce([correct[a][mode] for a in ATTACKS]))
    return {mode: {c: np.mean(v, axis=0) for c, v in d.items()} for mode, d in per.items()}


def analyze(samples_path: Path, base_path: Path | None = None, protocol: dict | None = None) -> dict:
    new = np.load(samples_path, allow_pickle=False)
    base_path = Path(base_path or str(new["base_path"]))
    base = np.load(base_path, allow_pickle=False)
    labels = new["labels"]
    if not np.array_equal(labels, base["labels"]):
        raise SystemExit(f"{base_path} holds different images than {samples_path}")
    data = {c: {k: (new if c == NEW_ATTACK else base)[f"{c}/{k}"]
                for k in ("raw_logits", "epsad_flags", "purified_logits")} for c in CONDITIONS}
    if len({d["purified_logits"].shape[1] for d in data.values()}) != 1:
        raise SystemExit("the base run and this run saved different numbers of purification runs; use the same --runs")
    per_image = replay(data, labels)
    rng = np.random.default_rng(0)
    columns = CONDITIONS + ("worst_four", "worst_five")
    report = {
        "protocol": protocol or {"analyzed_from": str(samples_path), "base": str(base_path)},
        "replay_accuracy": {mode: {c: float(per_image[mode][c].mean()) for c in columns} for mode in MODES},
        "epsad_flagged_fraction": {c: float(data[c]["epsad_flags"].mean()) for c in CONDITIONS},
        "raw_accuracy": {c: float((data[c]["raw_logits"].argmax(-1) == labels).mean()) for c in CONDITIONS},
        "evade_gate_search": {
            "seen_raw_misclassified_and_undetected": float(new[f"{NEW_ATTACK}/found"].mean()),
            "mean_surrogate_fraction_still_correct_at_kept_step": float(new[f"{NEW_ATTACK}/best_fraction"].mean()),
        },
    }
    differences = {}
    for column in ("worst_four", "worst_five", NEW_ATTACK):
        for other in ("epsad_routed_vote3", "always_single"):
            gain = per_image["arbitrated"][column] - per_image[other][column]
            differences[f"{column}: arbitrated minus {other}"] = {
                "points": float(100 * gain.mean()),
                "interval_95_points": [100 * v for v in paired_interval(gain, rng)]}
    report["replay_differences"] = differences
    end_to_end = {c: new[f"arbitrated/{c}/predictions"] == labels for c in CONDITIONS}
    report["end_to_end_arbitrated"] = {
        "accuracy": {**{c: float(v.mean()) for c, v in end_to_end.items()},
                     "worst_four": float(np.logical_and.reduce([end_to_end[a] for a in BASE_ATTACKS]).mean()),
                     "worst_five": float(np.logical_and.reduce([end_to_end[a] for a in ATTACKS]).mean())},
        "mean_purifications_per_image": {c: float(new[f"arbitrated/{c}/runs"].mean()) for c in CONDITIONS},
    }
    return report


def print_table(report: dict) -> None:
    columns = CONDITIONS + ("worst_four", "worst_five")
    print("\naccuracy %, replay from saved purification runs")
    print(f"{'':20s}" + "".join(f"{c[:12]:>13s}" for c in columns))
    for mode in MODES:
        print(f"{mode:20s}" + "".join(f"{100 * report['replay_accuracy'][mode][c]:13.1f}" for c in columns))
    e2e = report["end_to_end_arbitrated"]
    print(f"{'arbitrated, real run':20s}" + "".join(f"{100 * e2e['accuracy'][c]:13.1f}" for c in columns))
    print(f"{'  purifications':20s}" + "".join(f"{e2e['mean_purifications_per_image'][c]:13.2f}" for c in CONDITIONS))
    print("\nEPS-AD flagged:", {c: round(v, 3) for c, v in report["epsad_flagged_fraction"].items()})
    print("evade_gate search:", {k: round(v, 3) for k, v in report["evade_gate_search"].items()})
    for name, value in report["replay_differences"].items():
        low, high = value["interval_95_points"]
        print(f"  {name}: {value['points']:+.1f} [{low:+.1f}, {high:+.1f}]")


def collect(args, path: Path) -> dict:
    import torch

    from aidefense.adaptive import selective_pgd_gate_evasion
    from aidefense.data import cifar10_datasets, loader, resolve_device, seed_everything
    from aidefense.epsad import load_epsad
    from aidefense.evaluation import fixed_subset
    from aidefense.freqpure import FreqPure, load_freqpure
    from aidefense.pipeline import DefensePipeline
    from aidefense.training import load_classifier
    from vote_runs import purified_run_logits

    base_path = Path(args.base)
    candidates_path = base_path.with_suffix(".candidates.npz")
    if not base_path.exists() or not candidates_path.exists():
        raise SystemExit(f"run scripts/vote_adaptive.py first: {base_path} or {candidates_path} is missing")
    base_candidates = np.load(candidates_path, allow_pickle=False)

    device = resolve_device(args.device)
    seed_everything(args.seed)
    _, validation, test = cifar10_datasets(args.data_dir, args.seed, augment=False, download=True)
    dataset = fixed_subset(validation if args.split == "validation" else test, args.examples, args.seed + 300)
    if len(base_candidates["labels"]) != len(dataset):
        raise SystemExit(f"{candidates_path} has {len(base_candidates['labels'])} images, expected {len(dataset)}")
    classifier = load_classifier(args.classifier, device)
    purifier = load_freqpure(args.purifier, device)
    epsad = load_epsad(args.epsad, device)
    pipeline = DefensePipeline(classifier, purifier, None, epsad)
    surrogate = FreqPure(purifier.eps_model, dataclasses.replace(
        purifier.config, num_denoising_steps=args.surrogate_steps, ensemble_runs=1)).to(device)
    epsilon = args.epsilon / 255
    copies_per_pass = max(1, args.max_batch // args.batch_size)
    protocol = {
        "split": args.split, "examples": int(len(dataset)), "subset_seed": args.seed + 300, "seed": args.seed,
        "batch_seed": "seed + 2000 + batch index", "batch_size": args.batch_size,
        "threat_model": "white-box, L-infinity", "epsilon_linf": epsilon, "steps": args.steps,
        "step_size": args.step_size, "eot_samples": args.eot,
        "freqpure_surrogate_denoising_steps": args.surrogate_steps,
        "purified_tolerance": args.purified_tolerance, "new_attack": NEW_ATTACK,
        "base_attacks": list(BASE_ATTACKS), "base": str(base_path),
        "worst_case": "per image, over the listed attacks", "runs_per_candidate": args.runs,
        "replay": "modes from saved purification runs, averaged over cyclic 3-run windows",
        "end_to_end": "DefensePipeline.infer_arbitrated, one run per candidate",
        "epsad_flags": "one draw per candidate", "timing": "not measured",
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
    start = 0
    for index, (x, y) in enumerate(batches):
        rows = slice(start, start + len(y))
        start += len(y)
        part = parts / f"batch-{index:04d}.npz"
        if part.exists():
            print(f"batch {index + 1}/{len(batches)} already done", flush=True)
            continue
        if not np.array_equal(base_candidates["labels"][rows], y.numpy()):
            raise SystemExit(f"{candidates_path} does not hold the same images in the same order")
        torch.manual_seed(args.seed + 2000 + index)
        x, y = x.to(device), y.to(device)
        candidate, found, fraction = selective_pgd_gate_evasion(
            classifier, surrogate, epsad, x, y, epsilon, args.steps, args.step_size, args.eot,
            args.purified_tolerance)
        arrays = {"labels": y.cpu().numpy(), f"{NEW_ATTACK}/found": found.cpu().numpy(),
                  f"{NEW_ATTACK}/best_fraction": fraction.cpu().numpy(),
                  f"{NEW_ATTACK}/candidates": candidate.float().cpu().numpy()}
        with torch.no_grad():
            flags, scores = epsad.flags(candidate)
            arrays[f"{NEW_ATTACK}/raw_logits"] = classifier(candidate).float().cpu().numpy()
        arrays[f"{NEW_ATTACK}/epsad_flags"] = flags.cpu().numpy()
        arrays[f"{NEW_ATTACK}/epsad_scores"] = scores.double().cpu().numpy()
        arrays[f"{NEW_ATTACK}/purified_logits"] = purified_run_logits(
            classifier, purifier, candidate, args.runs, copies_per_pass).cpu().numpy()
        for condition in CONDITIONS:
            if condition == "clean":
                inputs = x
            elif condition == NEW_ATTACK:
                inputs = candidate
            else:
                inputs = torch.from_numpy(base_candidates[f"{condition}/candidates"][rows]).to(device)
            predictions, gate_flags, spent = pipeline.infer_arbitrated(inputs)
            arrays[f"arbitrated/{condition}/predictions"] = predictions.cpu().numpy()
            arrays[f"arbitrated/{condition}/flags"] = gate_flags.cpu().numpy()
            arrays[f"arbitrated/{condition}/runs"] = spent.cpu().numpy()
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
    np.savez_compressed(path.with_suffix(".npz"), base_path=np.array(str(base_path)),
                        **{k: v for k, v in merged.items() if not k.endswith("/candidates")})
    return protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--classifier", default="checkpoints/classifier.pt")
    parser.add_argument("--purifier", default="configs/freqpure-ref-once.json")
    parser.add_argument("--epsad", default="checkpoints/epsad.pt")
    parser.add_argument("--base", default="runs/vote/vote-adaptive.npz",
                        help="per-run logits written by scripts/vote_adaptive.py; its .candidates.npz must sit beside it")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--examples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=125)
    parser.add_argument("--epsilon", type=float, default=8.0, help="L-infinity budget in units of 1/255")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--step-size", type=float, default=0.007)
    parser.add_argument("--eot", type=int, default=10)
    parser.add_argument("--surrogate-steps", type=int, default=10)
    parser.add_argument("--purified-tolerance", type=float, default=0.3,
                        help="switch to hiding from EPS-AD once at most this fraction of EOT samples is still correct")
    parser.add_argument("--runs", type=int, default=5, help="independent purifications per candidate")
    parser.add_argument("--max-batch", type=int, default=192,
                        help="largest purifier batch when scoring; copies are purified together up to this size")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="runs/vote/vote-gate.json")
    parser.add_argument("--analyze", default=None, metavar="NPZ",
                        help="recompute the report from saved results instead of running the attack")
    args = parser.parse_args(argv)
    if min(args.runs, args.batch_size, args.max_batch, args.examples, args.steps, args.eot) < 1 or args.runs < 3:
        parser.error("counts must be positive and --runs at least 3")

    if args.analyze:
        path = Path(args.analyze).with_suffix(".json")
        report = analyze(Path(args.analyze), args.base if Path(args.base).exists() else None)
    else:
        path = Path(args.output)
        protocol = collect(args, path)
        report = analyze(path.with_suffix(".npz"), Path(args.base), protocol)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print_table(report)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
