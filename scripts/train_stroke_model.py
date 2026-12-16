"""CLI: (re)train and measure the learned stroke classifier from a tracked match.

Usage:
    python scripts/train_stroke_model.py <work folder> --reference export.xlsx \\
        --clock-offset 1.99 --labels-dir <folder holding splits.json> \\
        [--report results.json] [--no-save]

**Split guard - fails closed.** Before anything is read, the recording the
run was tracked from (its video's SHA-256, `video_checksum` in the work
folder's `manifest.json`) must be registered in the benchmark split manifest
(`splits.json` in `--labels-dir`) as **train**. A missing or unreadable
manifest, a run with no checksum, an unregistered recording, or one in the
val or test split is refused (exit 2), whether or not the model would be
saved - measuring on a test recording is tuning on it too. There is no
override, as in `scripts/export_ball_dataset.py`. Register a recording
deliberately with `scripts/register_split.py`. The reference export is not
identified by checksum: it must be the same match's export.

The first stroke model, `stroke-logreg-v1` (`tracking.models.STROKE_LOGREG`),
was trained, before this guard existed, on the 2026-08-21 match - a TEST
recording. This script now refuses that recording; v1 is retired as the
default and stays loadable by name, so nobody reads its agreement on
2026-08-21 as held-out. The default, `stroke-logreg-v2`
(`tracking.models.STROKE_LOGREG_V2`), was trained with this script on
2026-08-18 part 1, the one recording registered as train.

`<work folder>` is one tracking run's checkpoint folder (`manifest.json`,
`calibration.json`, `chunk_*.pkl` - what `scripts/track_match.py` keeps).
Its chunks are read with the tracker's own `CheckpointStore`, merged with
`stitch.merge_chunks` and turned into the very `HitContext`s a staged run
classifies, so the model is trained on exactly what it will be given.
Checkpoints are pickles: only point this at a folder the tracker made.

The labels are the Stroke column of a SwingVision export of the same match,
paired with the hits by time (`--clock-offset` is added to the export's
`Video Time`). They are **weak labels** - another product's output - so
everything printed is agreement with a weak reference, never accuracy.

What is measured, and how
-------------------------
* **Held-out split by time:** fitted on the first two thirds of the match,
  scored on the last third, against the rules on the very same shots
  (`--test-fraction`). Neighbouring shots of one rally never straddle the
  split except at its single edge.
* **Blocked cross-validation:** the match cut into contiguous blocks, each
  scored by a model fitted on the others.
* Per family precision and recall, the confusion, the abstain rate, and the
  calibration of the learned model's stated confidence.

Inside every fit the ridge penalty is chosen, the probabilities calibrated
(temperature scaling) and the abstain threshold set by blocked CV on the
training part alone, so no held-out shot informs its own score.

Unless `--no-save`, the final model is fitted on every paired shot and
written to the per-user weights folder (never the repository) as
`<--name>.json` (default: `StrokeModelConfig.model`), or to `--out`; its
SHA-256 is printed - pin it in that name's `tracking.models` entry or the
tracker refuses to load the file.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from tracking import benchmark, models, strokes  # noqa: E402
from tracking import stroke_model as sm  # noqa: E402
from tracking.config import StrokeModelConfig, TrackerConfig  # noqa: E402

L2_GRID = (0.3, 1.0, 3.0, 10.0, 30.0)


@dataclass
class TrainingSet:
    """The paired shots, in time order.

    Attributes:
        contexts: Each paired hit's context.
        features: (N, D) their features.
        targets: (N,) index into `stroke_model.CLASSES`, or -1 for a
            reference stroke the model does not learn (overhead, feed).
        reference: The reference's stroke text for each.
        times: Each hit's time on the video clock.
    """

    contexts: list
    features: np.ndarray
    targets: np.ndarray
    reference: list[str | None]
    times: np.ndarray

    @property
    def learnable(self) -> np.ndarray:
        """Mask of shots whose reference stroke is one of the three classes."""
        return self.targets >= 0


def build_parser() -> argparse.ArgumentParser:
    """Builds the command-line parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work", type=Path, help="a tracking run's checkpoint folder")
    parser.add_argument("--reference", type=Path, required=True, help="SwingVision .xlsx")
    parser.add_argument(
        "--clock-offset", type=float, required=True, help="added to the export's times (s)"
    )
    parser.add_argument("--test-fraction", type=float, default=StrokeModelConfig.test_fraction)
    parser.add_argument("--folds", type=int, default=StrokeModelConfig.folds)
    parser.add_argument(
        "--target-agreement", type=float, default=StrokeModelConfig.target_agreement
    )
    parser.add_argument("--report", type=Path, help="write the measurements here as JSON")
    parser.add_argument(
        "--name",
        default=StrokeModelConfig.model,
        help="the model's name, written into the file and used for provenance; its "
        "registry entry names the default output file (default: %(default)s)",
    )
    parser.add_argument("--out", type=Path, help="model file (default: the weights folder)")
    parser.add_argument("--no-save", action="store_true", help="measure only; write no model")
    parser.add_argument(
        "--labels-dir",
        type=Path,
        help="the benchmark folder holding the split manifest (splits.json); "
        "%%LOCALAPPDATA%%\\rally-ai\\benchmark by default. Training is refused unless the "
        "run's recording is registered there as train",
    )
    return parser


def check_split(work: Path, labels_dir: Path | None) -> str:
    """Refuses to train on a run unless its recording is registered as train.

    The recording is identified by the video SHA-256 the tracker wrote into
    the run's `manifest.json` (`video_checksum`), and looked up by that in
    the benchmark split manifest - never by a file or folder name.

    Args:
        work: The run's checkpoint folder.
        labels_dir: The folder holding `splits.json`; the default
            benchmark folder when None.

    Returns:
        The recording's SHA-256.

    Raises:
        benchmark.LabelFileError: When the run's recording is unknown, not
            registered, or registered outside train, or the split manifest
            is missing or unreadable.
    """
    from tracking.pipeline import CheckpointStore

    config = (
        benchmark.BenchmarkConfig(labels_dir=labels_dir)
        if labels_dir is not None
        else benchmark.BenchmarkConfig()
    )
    manifest = CheckpointStore(work).read_manifest() or {}
    checksum = manifest.get("video_checksum") if isinstance(manifest, dict) else None
    benchmark.check_recording_split(config, checksum, "train", what="Stroke training")
    return checksum


def load_contexts(work: Path, config: TrackerConfig) -> list:
    """Reads a run's checkpoints into the hit contexts a staged run classifies.

    Args:
        work: The run's checkpoint folder.
        config: Stitch, event and stroke settings.

    Returns:
        One `strokes.HitContext` per shot of the merged match.

    Raises:
        SystemExit: If the folder has no manifest or a chunk is missing.
    """
    from tracking.pipeline import CheckpointStore
    from tracking.stitch import merge_chunks

    store = CheckpointStore(work)
    manifest = store.read_manifest()
    if manifest is None:
        raise SystemExit(f"{work} has no readable manifest.json; is it a tracking work folder?")
    chunks = [store.load_chunk(window["index"]) for window in manifest["plan"]]
    missing = [w["index"] for w, chunk in zip(manifest["plan"], chunks) if chunk is None]
    if missing:
        raise SystemExit(f"Chunk checkpoint(s) {missing} in {work} could not be read.")
    stitched = merge_chunks(chunks, config.pipeline, config.events, config.players)
    del chunks
    return list(
        strokes.hit_contexts(stitched.events, stitched.players, stitched.poses, config.strokes)
    )


def build_training_set(
    contexts: Sequence,
    rows: Sequence,
    clock_offset: float,
    choice: StrokeModelConfig,
    stroke_config=None,
) -> TrainingSet:
    """Pairs hits with reference rows and computes their features.

    Args:
        contexts: Every hit's context.
        rows: The reference's shot rows.
        clock_offset: Added to the reference's times.
        choice: Pairing tolerances.
        stroke_config: Feature settings.

    Returns:
        The paired shots, in time order.
    """
    pairs = sm.pair_reference(
        contexts, rows, clock_offset, choice.tolerance, choice.serve_tolerance
    )
    chosen = [contexts[k] for k, _ in pairs]
    targets = []
    for _, row in pairs:
        name = sm.training_class(row.stroke)
        targets.append(-1 if name is None else sm.CLASSES.index(name))
    return TrainingSet(
        contexts=chosen,
        features=sm.feature_matrix(chosen, stroke_config),
        targets=np.array(targets, dtype=int),
        reference=[row.stroke for _, row in pairs],
        times=np.array([c.hit.pts for c in chosen], dtype=float),
    )


def choose_l2(features: np.ndarray, targets: np.ndarray, folds: int) -> float:
    """Picks the ridge penalty by blocked-CV log-loss.

    Args:
        features: (N, D), time order.
        targets: (N,) class indexes.
        folds: Contiguous blocks.

    Returns:
        The best penalty in `L2_GRID`.
    """
    best, best_loss = L2_GRID[0], float("inf")
    for l2 in L2_GRID:
        held = sm.out_of_fold_logits(features, targets, folds, l2, len(sm.CLASSES))
        temperature = sm.fit_temperature(held, targets)
        prob = sm.softmax(held / temperature)
        loss = float(-np.log(np.clip(prob[np.arange(len(targets)), targets], 1e-12, 1)).mean())
        if loss < best_loss:
            best, best_loss = l2, loss
    return best


def fit(data: TrainingSet, mask: np.ndarray, choice: StrokeModelConfig) -> sm.StrokeModel:
    """Fits a model on the learnable shots under a mask, everything chosen inside.

    Args:
        data: The paired shots.
        mask: Which of them may be used.
        choice: Folds and target agreement.

    Returns:
        The calibrated, thresholded model.
    """
    use = mask & data.learnable
    l2 = choose_l2(data.features[use], data.targets[use], choice.folds)
    return sm.train_stroke_model(data.features[use], data.targets[use], choice, l2)


def classifiers(model: sm.StrokeModel, stroke_config=None) -> dict:
    """Every classifier compared: the rules, the learned model, each hybrid.

    Args:
        model: The learned model.
        stroke_config: Rule thresholds and feature settings.

    Returns:
        Name ("rules", "learned", "hybrid_<policy>") to classifier.
    """
    rules = strokes.RuleStrokeClassifier(stroke_config)
    learned = sm.LearnedStrokeClassifier(model, stroke_config)
    out = {"rules": rules, "learned": learned}
    for policy in sm.HYBRID_POLICIES:
        out[f"hybrid_{policy}"] = sm.HybridStrokeClassifier(rules, learned, policy)
    return out


def families(classifier, contexts: Sequence) -> list[str | None]:
    """The stroke family a classifier names for each hit (None = abstained)."""
    return [sm.family(classifier.classify(c).stroke.value) for c in contexts]


def score(
    data: TrainingSet, mask: np.ndarray, model: sm.StrokeModel, stroke_config=None
) -> dict:
    """Scores rules, learned and both hybrids on the masked shots.

    Args:
        data: The paired shots.
        mask: The shots to score (held out from `model`'s fit).
        model: The learned model.
        stroke_config: Rule thresholds.

    Returns:
        Per classifier an `agreement_report`, plus the learned model's
        calibration and its threshold.
    """
    contexts = [c for c, keep in zip(data.contexts, mask) if keep]
    reference = [sm.family(r) for r, keep in zip(data.reference, mask) if keep]
    out = {
        name: sm.agreement_report(reference, families(classifier, contexts))
        for name, classifier in classifiers(model, stroke_config).items()
    }
    learned = sm.LearnedStrokeClassifier(model, stroke_config)
    top, right = [], []
    for context, ref in zip(contexts, data.targets[mask]):
        if ref < 0:
            continue
        prob = learned.probabilities(context)
        best = max(prob, key=prob.get)
        top.append(prob[best])
        right.append(sm.CLASSES.index(best) == ref)
    out["learned_calibration"] = sm.calibration_report(top, right)
    out["learned_threshold"] = round(model.threshold, 3)
    return out


def measure(data: TrainingSet, choice: StrokeModelConfig, stroke_config=None) -> dict:
    """The held-out split and the blocked cross-validation.

    Args:
        data: The paired shots, in time order.
        choice: Split, folds, target agreement.
        stroke_config: Rule thresholds and feature settings.

    Returns:
        {"held_out": ..., "blocked_cv": ...}, each with every classifier's
        agreement on the same shots.
    """
    count = len(data.times)
    cut = int(round(count * (1 - choice.test_fraction)))
    train = np.arange(count) < cut
    model = fit(data, train, choice)
    held_out = score(data, ~train, model, stroke_config)
    held_out["train_shots"] = int(train.sum())
    held_out["train_learnable"] = int((train & data.learnable).sum())
    held_out["split_at_seconds"] = round(float(data.times[cut]), 2) if cut < count else None
    folds = []
    pooled: dict[str, list] = {}
    for block in sm.blocked_folds(count, choice.folds):
        test = np.zeros(count, dtype=bool)
        test[block] = True
        fold_model = fit(data, ~test, choice)
        scored = score(data, test, fold_model, stroke_config)
        folds.append(
            {
                "span_seconds": [round(float(data.times[block[0]]), 1),
                                 round(float(data.times[block[-1]]), 1)],
                **{k: v["agreement"] for k, v in scored.items() if isinstance(v, dict)
                   and "agreement" in v},
                **{f"{k}_abstain": v["abstain_rate"] for k, v in scored.items()
                   if isinstance(v, dict) and "abstain_rate" in v},
            }
        )
        contexts = [c for c, keep in zip(data.contexts, test) if keep]
        for name, classifier in classifiers(fold_model, stroke_config).items():
            pooled.setdefault(name, []).extend(families(classifier, contexts))
    reference = [sm.family(r) for r in data.reference]
    blocked = {name: sm.agreement_report(reference, named) for name, named in pooled.items()}
    return {"held_out": held_out, "blocked_cv": {"pooled": blocked, "folds": folds}}


def summary_lines(report: dict) -> list[str]:
    """The measurements as lines for a person.

    Args:
        report: `measure`'s output plus dataset counts.

    Returns:
        Lines, every rate labelled as agreement with a weak reference.
    """
    lines = [
        "Agreement with a WEAK reference (the SwingVision export's Stroke column) - not accuracy.",
        f"Paired shots: {report['dataset']['paired']} "
        f"({report['dataset']['learnable']} with a learnable label: "
        f"{report['dataset']['by_class']}).",
    ]
    for part, title in (("held_out", "Held out (last third by time)"),
                        ("blocked_cv", "Blocked cross-validation (pooled)")):
        block = report[part] if part == "held_out" else report[part]["pooled"]
        lines.append(f"{title}:")
        for name, r in block.items():
            if not isinstance(r, dict) or "agree" not in r:
                continue
            lines.append(
                f"  {name:22s} agree {r['agree']}/{r['named']} named "
                f"({r['agreement']}), abstained {r['abstained']}/{r['shots']} "
                f"({r['abstain_rate']}), agree over all {r['agree_over_all_shots']}"
            )
    calib = report["held_out"]["learned_calibration"]
    lines.append(
        f"Learned calibration on held-out shots: ECE {calib['ece']}, "
        f"Brier {calib['brier_top_class']}"
    )
    return lines


def main(argv: list[str] | None = None) -> int:
    """Runs the CLI.

    Args:
        argv: Arguments; `sys.argv[1:]` when None.

    Returns:
        The process exit code: 2 when the split guard refuses the run.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    try:
        recording = check_split(args.work, args.labels_dir)
    except benchmark.LabelFileError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    from swingvision_import.config import ImportConfig
    from swingvision_import.parse import SwingVisionParser

    config = TrackerConfig()
    choice = StrokeModelConfig(
        model=args.name,
        test_fraction=args.test_fraction,
        folds=args.folds,
        target_agreement=args.target_agreement,
    )
    contexts = load_contexts(args.work, config)
    rows = SwingVisionParser(ImportConfig()).parse(args.reference).shots
    data = build_training_set(contexts, rows, args.clock_offset, choice, config.strokes)
    if int(data.learnable.sum()) < 3 * choice.folds:
        raise SystemExit(f"Only {int(data.learnable.sum())} paired shots: too few to train on.")
    report = {
        "caveat": "Every rate is agreement with a weak reference (another product's export), "
        "never accuracy.",
        "dataset": {
            "hits": len(contexts),
            "reference_rows": len(rows),
            "paired": len(data.times),
            "learnable": int(data.learnable.sum()),
            "by_class": dict(Counter(sm.CLASSES[t] for t in data.targets if t >= 0)),
            "unlearnable_reference": dict(
                Counter(r for r, t in zip(data.reference, data.targets) if t < 0)
            ),
            "clock_offset": args.clock_offset,
            "recording_sha256": recording,
            "split": "train",
        },
    }
    report.update(measure(data, choice, config.strokes))
    for line in summary_lines(report):
        print(line)
    if not args.no_save:
        final = fit(data, np.ones(len(data.times), dtype=bool), choice)
        final.meta.update(
            {
                "trained_on": "tracker checkpoints of one match, labelled by the owner's own "
                "SwingVision export (weak labels)",
                "examples": int(data.learnable.sum()),
                "by_class": report["dataset"]["by_class"],
                "clock_offset": args.clock_offset,
                "recording_sha256": recording,
                "split": "train",
                "held_out_learned": report["held_out"]["learned"]["agreement"],
                "held_out_rules": report["held_out"]["rules"]["agreement"],
            }
        )
        out = args.out or models.default_weights_dir() / f"{args.name}.json"
        checksum = final.save(out)
        report["model"] = {
            "name": args.name,
            "path": str(out),
            "sha256": checksum,
            "threshold": final.threshold,
        }
        print(f"Wrote {out}")
        print(f"SHA-256 {checksum} - pin it as the sha256 of {args.name}'s tracking.models entry.")
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
