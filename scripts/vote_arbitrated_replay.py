"""Replay the arbitrated mode on the saved transfer-attack and C&W runs.

``scripts/vote_runs.py`` stored, for every test image and condition, the raw
classifier logits, the EPS-AD flag, and the logits of five independent
purifications. The arbitrated mode (``DefensePipeline.infer_arbitrated``) is a
decision rule over exactly those quantities, so its output on these images can
be computed without running a model again. This script does that and writes
the numbers the report quotes for the arbitrated mode on the full test set and
on C&W, which no other result file holds:

* accuracy of every mode per condition, averaged over the cyclic three-run
  windows of the saved purifications, with paired bootstrap intervals for the
  arbitrated mode against EPS-AD routing with a 3-vote and against a single
  always-on purification;
* how often independent purifications agree when the first one contradicts
  the raw prediction, and how often they are right when they agree (the
  observation the unanimity rule rests on);
* purifications spent per image and an estimate of UNet calls per image;
* how many images a 3-vote fixes and breaks relative to a single purification.

CPU only; needs numpy and the ``.npz`` files written by ``vote_runs.py``.

Usage (from the repository root):
    python scripts/vote_arbitrated_replay.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

from vote_gate_attack import mode_correct
from vote_runs import hard_vote, paired_interval

EPSAD_UNET_CALLS = 20          # EPS-AD: one diffusion-model call per noise level
PURIFICATION_UNET_CALLS = 101  # FreqPure, reference computed once: 100 reverse steps + 1


def agreement(raw, purified, labels, mask) -> dict:
    """Among ``mask`` rows whose first purified label differs from the raw label."""
    fired = mask & (purified[:, 0] != raw)
    unanimous = (purified[:, 0] == purified[:, 1]) & (purified[:, 1] == purified[:, 2])
    both = fired & unanimous
    return {"count": int(fired.sum()), "fraction_of_all_images": float(fired.mean()),
            "unanimous": int(both.sum()), "unanimous_and_correct": int((both & (purified[:, 0] == labels)).sum()),
            "raw_was_correct": int((fired & (raw == labels)).sum())}


def summarize(samples, name: str, seed: int = 0) -> dict:
    labels = samples[f"{name}/labels"]
    raw_logits = samples[f"{name}/raw_logits"]
    flags = samples[f"{name}/epsad_flags"].astype(bool)
    logits = samples[f"{name}/purified_logits"].astype(np.float64)
    raw = raw_logits.argmax(-1)
    runs = logits.shape[1]
    windows = [[(start + offset) % runs for offset in range(3)] for start in range(runs)]
    modes = ("always_single", "always_vote3", "epsad_routed_single", "epsad_routed_vote3",
             "arbitrated", "arbitrated_two_agree")
    correct = {mode: [] for mode in modes}
    spent, agree_all, agree_unflagged = [], [], []
    for window in windows:
        three = logits[:, window]
        purified = three.argmax(-1)
        for mode, value in mode_correct(raw_logits, flags, three, labels).items():
            correct[mode].append(value)
        correct["epsad_routed_single"].append(np.where(flags, purified[:, 0], raw) == labels)
        # Variant for comparison: any two of the three purifications may overturn the raw label.
        pair = np.where(purified[:, 1] == purified[:, 0], purified[:, 0],
                        np.where(purified[:, 2] == purified[:, 0], purified[:, 0],
                                 np.where(purified[:, 2] == purified[:, 1], purified[:, 1], raw)))
        fired = purified[:, 0] != raw
        correct["arbitrated_two_agree"].append(
            np.where(flags, hard_vote(three), np.where(fired, pair, raw)) == labels)
        spent.append(np.where(flags | fired, 3, 1))
        agree_all.append(agreement(raw, purified, labels, np.ones(len(labels), dtype=bool)))
        agree_unflagged.append(agreement(raw, purified, labels, ~flags))
    per_image = {mode: np.mean(value, axis=0) for mode, value in correct.items()}
    mean_spent = float(np.mean(spent))
    rng = np.random.default_rng(seed)

    def difference(a, b):
        gain = per_image[a] - per_image[b]
        return {"points": float(100 * gain.mean()), "interval_95_points": [100 * v for v in paired_interval(gain, rng)]}

    def pooled(entries):
        total = {key: sum(entry[key] for entry in entries) for key in entries[0] if key != "fraction_of_all_images"}
        return {
            "images_per_window": total["count"] / len(entries),
            "fraction_of_all_images": float(np.mean([entry["fraction_of_all_images"] for entry in entries])),
            "unanimous_fraction": total["unanimous"] / total["count"] if total["count"] else None,
            "correct_when_unanimous": total["unanimous_and_correct"] / total["unanimous"] if total["unanimous"] else None,
            "raw_was_correct_fraction": total["raw_was_correct"] / total["count"] if total["count"] else None,
        }

    first = logits[:, windows[0]]
    single_first = first[:, 0].argmax(-1) == labels
    vote_first = hard_vote(first) == labels
    flagged = float(flags.mean())
    return {
        "examples": int(len(labels)), "purification_runs_saved": int(runs),
        "raw_accuracy": float((raw == labels).mean()), "epsad_flagged_fraction": flagged,
        "accuracy": {mode: float(value.mean()) for mode, value in per_image.items()},
        "arbitrated_minus_epsad_routed_vote3": difference("arbitrated", "epsad_routed_vote3"),
        "arbitrated_minus_always_single": difference("arbitrated", "always_single"),
        "arbitrated_mean_purifications_per_image": mean_spent,
        "estimated_unet_calls_per_image": {
            "always_single": PURIFICATION_UNET_CALLS, "always_vote3": 3 * PURIFICATION_UNET_CALLS,
            "epsad_routed_vote3": EPSAD_UNET_CALLS + 3 * PURIFICATION_UNET_CALLS * flagged,
            "arbitrated": EPSAD_UNET_CALLS + PURIFICATION_UNET_CALLS * mean_spent},
        "first_purification_contradicts_raw": {"all_images": pooled(agree_all),
                                               "epsad_unflagged_images": pooled(agree_unflagged)},
        "vote3_against_single_first_window": {"fixed": int((~single_first & vote_first).sum()),
                                              "broken": int((single_first & ~vote_first).sum())},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", nargs="+", default=["runs/vote/vote-test.npz", "runs/vote/vote-cw.npz"])
    parser.add_argument("--output", default="runs/vote/vote-arbitrated-replay.json")
    args = parser.parse_args(argv)
    conditions = {}
    for path in args.inputs:
        samples = np.load(path, allow_pickle=False)
        for name in sorted({key.split("/")[0] for key in samples.files}):
            conditions[name] = {"source": str(Path(path).as_posix()), **summarize(samples, name)}
    report = {
        "protocol": {
            "method": "replay of saved per-run logits; no model is run",
            "inputs": [str(Path(path).as_posix()) for path in args.inputs],
            "windows": "every cyclic window of three of the saved purification runs, averaged",
            "arbitrated": "EPS-AD-flagged: majority of three purifications; unflagged: raw label unless "
                          "three purifications all agree on another label",
            "arbitrated_two_agree": "as arbitrated, but two agreeing purifications overturn the raw label",
            "unet_calls": {"epsad": EPSAD_UNET_CALLS, "purification": PURIFICATION_UNET_CALLS,
                           "note": "estimate from call counts, not a timing"},
        },
        "conditions": conditions,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{'condition':11s} {'always-1':>9s} {'always-v3':>9s} {'eps-1':>7s} {'eps-v3':>7s} {'arbitr.':>8s} {'2-agree':>8s} {'purif.':>7s} {'calls':>6s}")
    for name, c in conditions.items():
        a = c["accuracy"]
        print(f"{name:11s} {100*a['always_single']:9.1f} {100*a['always_vote3']:9.1f} {100*a['epsad_routed_single']:7.1f} "
              f"{100*a['epsad_routed_vote3']:7.1f} {100*a['arbitrated']:8.1f} {100*a['arbitrated_two_agree']:8.1f} "
              f"{c['arbitrated_mean_purifications_per_image']:7.2f} {c['estimated_unet_calls_per_image']['arbitrated']:6.0f}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
