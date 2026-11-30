"""Export real examples for the offline demo page (``demo/index.html``).

The arbitrated defense (``DefensePipeline.infer_arbitrated``) is a small
decision tree with nine exits:

* A1-A3: EPS-AD flags the image and three purifications vote;
* B1-B2: unflagged, and one purification agrees with the raw prediction;
* C1-C4: unflagged, the purification disagrees, and two more runs decide
  whether the raw prediction is overturned (only if all three agree).

This script takes the 1,000 test images of the adaptive evaluation, builds six
kinds of input from each (clean, transfer PGD 8/255, transfer C&W, and the
three white-box attacks whose candidates ``vote_adaptive.py`` and
``vote_gate_attack.py`` saved), runs the defense on every one, and records
which exit it took. It then samples a few images per (input, exit) cell with a
fixed seed and writes them, with every intermediate image and prediction, into
a single self-contained HTML page built from ``demo/template.html``. Nothing in
the page is drawn by hand; the counts in its table are the counts of this run.

About ten minutes on an RTX 5090. Needs the saved candidates under
``runs/vote/``; without them the white-box columns are left out.

Usage (from the repository root):
    python scripts/export_demo.py

After editing ``demo/template.html``, rebuild the page without rerunning the
models:
    python scripts/export_demo.py --from-data demo/demo-data.json
"""

import argparse
import base64
import io
import json
from datetime import date
from pathlib import Path

import numpy as np

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
CONDITIONS = (
    ("clean", "Clean", "Untouched test images."),
    ("pgd_8_255", "PGD 8/255", "Transfer attack: 20-step PGD against the bare classifier, L-infinity 8/255."),
    ("cw_l2", "C&W", "Transfer attack: Carlini-Wagner L2 against the bare classifier; the smallest change that flips it."),
    ("evade_epsad", "Evade detector", "White-box: fool the classifier while staying under the EPS-AD threshold."),
    ("purify", "Attack purifier", "White-box: PGD through a FreqPure surrogate, so the image survives purification."),
    ("evade_gate", "Attack gate", "White-box: fool the classifier, stay under the threshold, and make purification inconsistent."),
)
EXITS = (
    ("A1", "flagged", "Three purifications agree, right", True),
    ("A2", "flagged", "Split vote, majority right", True),
    ("A3", "flagged", "Vote wrong", False),
    ("B1", "agrees", "Raw prediction kept, right", True),
    ("B2", "agrees", "Raw prediction kept, wrong", False),
    ("C1", "disagrees", "Unanimous, overturned, now right", True),
    ("C2", "disagrees", "Unanimous, overturned, now wrong", False),
    ("C3", "disagrees", "Not unanimous, raw kept, right", True),
    ("C4", "disagrees", "Not unanimous, raw kept, wrong", False),
)


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)


def decide(raw_logits, flags, purified_logits, labels) -> dict:
    """Exit and mode outputs per image, from the same quantities ``infer_arbitrated`` uses."""
    raw = raw_logits.argmax(-1)
    purified = purified_logits.argmax(-1)                                   # (N, 3)
    votes = np.eye(raw_logits.shape[-1])[purified].sum(1)
    vote = (votes + 0.5 * softmax(purified_logits).mean(1)).argmax(-1)
    unanimous = (purified[:, 0] == purified[:, 1]) & (purified[:, 1] == purified[:, 2])
    fired = purified[:, 0] != raw
    arbitrated = np.where(flags, vote, np.where(fired & unanimous, purified[:, 0], raw))
    exits = np.empty(len(labels), dtype="<U2")
    exits[flags & unanimous & (vote == labels)] = "A1"
    exits[flags & ~unanimous & (vote == labels)] = "A2"
    exits[flags & (vote != labels)] = "A3"
    exits[~flags & ~fired & (raw == labels)] = "B1"
    exits[~flags & ~fired & (raw != labels)] = "B2"
    exits[~flags & fired & unanimous & (purified[:, 0] == labels)] = "C1"
    exits[~flags & fired & unanimous & (purified[:, 0] != labels)] = "C2"
    exits[~flags & fired & ~unanimous & (raw == labels)] = "C3"
    exits[~flags & fired & ~unanimous & (raw != labels)] = "C4"
    return {"exit": exits, "raw": raw, "purified": purified, "vote": vote,
            "outputs": {"none": raw, "always": purified[:, 0], "selective": np.where(flags, vote, raw),
                        "arbitrated": arbitrated}}


def png(image: np.ndarray) -> str:
    """Base64 PNG of a (3, H, W) uint8 image."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image.transpose(1, 2, 0)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def to_uint8(images) -> np.ndarray:
    return (images.clamp(0, 1) * 255).round().to("cpu").numpy().astype(np.uint8)


def collect(args) -> dict:
    import torch
    from torch.utils.data import Subset

    from aidefense.attacks import cw_l2, pgd
    from aidefense.data import cifar10_datasets, loader, resolve_device, seed_everything
    from aidefense.epsad import load_epsad
    from aidefense.evaluation import fixed_subset
    from aidefense.freqpure import load_freqpure
    from aidefense.training import load_classifier

    device = resolve_device(args.device)
    seed_everything(args.seed)
    _, _, test = cifar10_datasets(args.data_dir, args.seed, augment=False, download=True)
    # The adaptive evaluation's subset, so the saved white-box candidates line up by position.
    dataset = Subset(fixed_subset(test, 1000, args.seed + 300), range(args.examples))
    classifier = load_classifier(args.classifier, device)
    purifier = load_freqpure(args.purifier, device)
    epsad = load_epsad(args.epsad, device)

    saved = {}
    for path, names in ((Path(args.candidates), ("evade_epsad", "purify")), (Path(args.gate_candidates), ("evade_gate",))):
        if path.exists():
            with np.load(path, allow_pickle=False) as file:
                for name in names:
                    saved[name] = (file[f"{name}/candidates"][:args.examples], file["labels"][:args.examples])
        else:
            print(f"{path} not found: leaving out {', '.join(names)}", flush=True)
    conditions = [c for c in CONDITIONS if c[0] in ("clean", "pgd_8_255", "cw_l2") or c[0] in saved]

    store = {c[0]: {"inputs": [], "purified": [], "raw_logits": [], "purified_logits": [], "flags": [], "scores": []}
             for c in conditions}
    originals, labels = [], []
    start = 0
    batches = loader(dataset, args.batch_size, False, args.seed, 0)
    for index, (x, y) in enumerate(batches):
        rows = slice(start, start + len(y))
        start += len(y)
        x, y = x.to(device), y.to(device)
        originals.append(to_uint8(x))
        labels.append(y.cpu().numpy())
        for name, _, _ in conditions:
            if name == "clean":
                inputs = x
            elif name == "pgd_8_255":
                inputs = pgd(classifier, x, y, 8 / 255, steps=20, step_size=1 / 255)
            elif name == "cw_l2":
                inputs, _ = cw_l2(classifier, x, y, steps=100, binary_search_steps=3)
            else:
                candidates, candidate_labels = saved[name]
                if not np.array_equal(candidate_labels[rows], y.cpu().numpy()):
                    raise SystemExit(f"the saved {name} candidates are not for these images")
                inputs = torch.from_numpy(candidates[rows]).to(device)
            with torch.no_grad():
                flags, scores = epsad.flags(inputs)
                raw_logits = classifier(inputs)
                # Three independent purifications of every image in one pass.
                purified = purifier(inputs.repeat(3, 1, 1, 1))
                purified_logits = classifier(purified).view(3, len(y), -1).permute(1, 0, 2)
            entry = store[name]
            entry["inputs"].append(inputs.detach().float().cpu().numpy())
            entry["purified"].append(to_uint8(purified).reshape(3, len(y), *x.shape[1:]).transpose(1, 0, 2, 3, 4))
            entry["raw_logits"].append(raw_logits.float().cpu().numpy())
            entry["purified_logits"].append(purified_logits.float().cpu().numpy())
            entry["flags"].append(flags.cpu().numpy())
            entry["scores"].append(scores.double().cpu().numpy())
        print(f"batch {index + 1}/{len(batches)} done", flush=True)

    originals, labels = np.concatenate(originals), np.concatenate(labels)
    data = {name: {key: np.concatenate(value) for key, value in entry.items()} for name, entry in store.items()}
    return {"conditions": conditions, "data": data, "originals": originals, "labels": labels,
            "threshold": float(epsad.threshold), "epsad_steps": int(epsad.steps),
            "purifier": getattr(purifier, "spec", None), "device": str(device)}


def build(collected: dict, args) -> dict:
    labels, originals = collected["labels"], collected["originals"]
    rng = np.random.default_rng(args.seed)
    table, accuracy, examples, score_range = {}, {}, [], [np.inf, -np.inf]
    decisions = {name: decide(d["raw_logits"], d["flags"].astype(bool), d["purified_logits"], labels)
                 for name, d in collected["data"].items()}
    for name, _, _ in collected["conditions"]:
        d, decision = collected["data"][name], decisions[name]
        table[name] = {code: int((decision["exit"] == code).sum()) for code, _, _, _ in EXITS}
        accuracy[name] = {mode: float((prediction == labels).mean()) for mode, prediction in decision["outputs"].items()}
        accuracy[name]["flagged"] = float(d["flags"].mean())
        score_range = [min(score_range[0], float(d["scores"].min())), max(score_range[1], float(d["scores"].max()))]
        raw_probability = softmax(d["raw_logits"].astype(np.float64))
        purified_probability = softmax(d["purified_logits"].astype(np.float64))
        for code, _, _, _ in EXITS:
            members = np.flatnonzero(decision["exit"] == code)
            chosen = np.sort(rng.choice(members, size=min(args.per_cell, len(members)), replace=False))
            for i in chosen:
                difference = d["inputs"][i] - originals[i].astype(np.float32) / 255
                peak = float(np.abs(difference).max())
                example = {
                    "condition": name, "exit": code, "image": int(i), "label": int(labels[i]),
                    "original": png(originals[i]),
                    "input": png((np.clip(d["inputs"][i], 0, 1) * 255).round().astype(np.uint8)),
                    "linf_255": peak * 255, "l2": float(np.sqrt((difference ** 2).sum())),
                    "raw": [round(float(p), 4) for p in raw_probability[i]],
                    "score": float(d["scores"][i]), "flagged": bool(d["flags"][i]),
                    "purified": [{"image": png(d["purified"][i, run]),
                                  "probabilities": [round(float(p), 4) for p in purified_probability[i, run]]}
                                 for run in range(3)],
                    "vote": int(decision["vote"][i]),
                    "outputs": {mode: int(prediction[i]) for mode, prediction in decision["outputs"].items()},
                    # The same image under the other kinds of input, so the page can link across columns.
                    "elsewhere": {other: str(decisions[other]["exit"][i]) for other in decisions if other != name},
                }
                if peak > 0:
                    example["difference"] = png(((0.5 + difference / (2 * peak)) * 255).round().astype(np.uint8))
                    example["difference_gain"] = 0.5 / peak
                examples.append(example)
    return {
        "meta": {
            "generated": date.today().isoformat(), "images": int(len(labels)), "split": "test",
            "subset_seed": args.seed + 300, "seed": args.seed, "per_cell": args.per_cell,
            "threshold": collected["threshold"], "score_range": score_range, "classes": list(CLASSES),
            "device": collected["device"], "purifier": collected["purifier"], "epsad_steps": collected["epsad_steps"],
            "conditions": [{"key": key, "name": name, "note": note} for key, name, note in collected["conditions"]],
            "exits": [{"key": key, "group": group, "name": name, "correct": correct} for key, group, name, correct in EXITS],
        },
        "table": table, "accuracy": accuracy, "examples": examples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--classifier", default="checkpoints/classifier.pt")
    parser.add_argument("--purifier", default="configs/freqpure-ref-once.json")
    parser.add_argument("--epsad", default="checkpoints/epsad.pt")
    parser.add_argument("--candidates", default="runs/vote/vote-adaptive.candidates.npz")
    parser.add_argument("--gate-candidates", default="runs/vote/vote-gate.candidates.npz")
    parser.add_argument("--examples", type=int, default=1000, help="how many of the 1,000 adaptive-evaluation images to use")
    parser.add_argument("--per-cell", type=int, default=4, help="images sampled per (input, exit) cell")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--template", default="demo/template.html")
    parser.add_argument("--output", default="demo/index.html")
    parser.add_argument("--from-data", help="rebuild the page from a demo-data.json written by an earlier run")
    args = parser.parse_args(argv)
    if not 1 <= args.examples <= 1000 or args.per_cell < 1 or args.batch_size < 1:
        parser.error("--examples must be in [1, 1000]; --per-cell and --batch-size must be positive")
    template = Path(args.template).read_text(encoding="utf-8")
    if template.count("__DEMO_DATA__") != 1:
        raise SystemExit(f"{args.template} must contain the placeholder __DEMO_DATA__ exactly once")

    if args.from_data:
        report = json.loads(Path(args.from_data).read_text(encoding="utf-8"))
    else:
        report = build(collect(args), args)
    payload = json.dumps(report, separators=(",", ":")).replace("</", "<\\/")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__DEMO_DATA__", payload), encoding="utf-8")
    if not args.from_data:
        output.with_name("demo-data.json").write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"\n{len(report['examples'])} examples from {report['meta']['images']} images")
    for name, counts in report["table"].items():
        print(f"  {name:12s} " + " ".join(f"{code}:{count}" for code, count in counts.items()))
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
