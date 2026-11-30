#!/usr/bin/env python3
"""Summarize all controlled PRM groups on identical previously revealed dev64 inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

GROUPS = ("common480-legacy", "common480-causal", "full693-causal")


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_frozen_pairs(path, expected_sha256):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("分叉标签文件与冻结 SHA-256 不一致")
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def interval(values):
    import numpy as np

    a = np.asarray(values, dtype=float)
    indices = np.random.default_rng(42).integers(0, len(a), size=(10000, len(a)))
    return {"mean": float(a.mean()), "ci95": np.percentile(a[indices].mean(axis=1), [2.5,97.5]).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    args = p.parse_args()
    locked = load(args.runs / "evaluation-inputs.json")
    inputs = locked["inputs"]
    pairs = load_frozen_pairs(args.evaluation / "primary-pairs.jsonl", locked["pairs_sha256"])
    natural = rows(Path(inputs["natural"]["path"]))
    ids = [row["task_id"] for row in natural]
    if len(ids) != len(set(ids)) or len(ids) != 64 or [row["task_id"] for row in pairs] != ids:
        raise ValueError("Expected the frozen 64 aligned natural/pair tasks")
    if sum(row["status"] == "valid_contrast" for row in pairs) != 36:
        raise ValueError("Contrast coverage changed")
    labels = ("old-reference",) + GROUPS
    predictions = {}
    for label in labels:
        for side in ("target", "alternative", "natural"):
            path = (args.evaluation / ("old-" + side + "-scores.json") if label == "old-reference"
                    else args.runs / (label + "-" + side + "-scores.json"))
            data = load(path)
            original = inputs[side]
            if (hashlib.sha256(Path(original["path"]).read_bytes()).hexdigest() != original["sha256"]
                    or data["input_sha256"] != original["sha256"] or data["rejected"]
                    or data["total_samples"] != 64 or data["device"] != "cuda"
                    or data["policy_context_length"] != 2048 or data["policy_max_new_tokens"] != 128
                    or [row["task_id"] for row in data["predictions"]] != ids):
                raise ValueError("Scoring input, precision metadata or task coverage changed")
            predictions[label, side] = data["predictions"]
            reference = predictions["old-reference", side]
            for old, new in zip(reference, data["predictions"]):
                if len(old["prefix_traces"]) != len(new["prefix_traces"]):
                    raise ValueError("Prefix coverage differs across scorers")
                for key in ("input_ids_sha256", "score_token_index", "skip_reason", "asin_length_fallback"):
                    if [t[key] for t in old["prefix_traces"]] != [t[key] for t in new["prefix_traces"]]:
                        raise ValueError("Scoring views differ across checkpoints")
                if not math.isclose(math.fsum(new["step_scores"]), new["total"], abs_tol=1e-7):
                    raise ValueError("Prediction sum differs from total")
    metrics, details = {}, {}
    for label in labels:
        records = []
        for index, pair in enumerate(pairs):
            branch, delta = pair["branch"], pair["environment_delta"]
            target, alternative = [predictions[label, side][index] for side in ("target", "alternative")]
            gap = target["step_scores"][branch] - alternative["step_scores"][branch]
            truth = [pair[side]["final_reward"] if pair[side]["done"] else 0.0
                     for side in ("target", "alternative")]
            values = [target["total"], alternative["total"]]
            natural_truth = natural[index]["final_reward"] if natural[index]["done"] else 0.0
            records.append({"task_id": ids[index],
                "paired_mse": statistics.mean([(x-y)**2 for x,y in zip(values,truth)]),
                "natural_mse": (predictions[label,"natural"][index]["total"] - natural_truth)**2,
                "correct": int(gap * delta > abs(delta) * 1e-5) if delta else None,
                "margin": gap * (1 if delta > 0 else -1) if delta else None,
                "abs_branch_gap": abs(gap)})
        valid = [row for row in records if row["correct"] is not None]
        details[label] = records
        metrics[label] = {"directional_correct": sum(row["correct"] for row in valid),
                         "directional_pairs": len(valid),
                         "mean_signed_click_margin": statistics.mean(row["margin"] for row in valid),
                         "median_abs_click_gap_contrast36": statistics.median(row["abs_branch_gap"] for row in valid),
                         "paired_mse_all64": statistics.mean(row["paired_mse"] for row in records),
                         "natural_mse64": statistics.mean(row["natural_mse"] for row in records)}
    comparisons = {}
    for before, after in ((GROUPS[0],GROUPS[1]),(GROUPS[1],GROUPS[2]),("old-reference",GROUPS[2])):
        delta = {}
        for key in ("correct","margin","paired_mse","natural_mse"):
            values = [b[key]-a[key] for a,b in zip(details[before],details[after])
                      if a[key] is not None]
            delta[key] = interval(values)
        comparisons[after + "_minus_" + before] = delta
    result = {"scope": "already revealed dev64; diagnostic only", "metrics": metrics,
              "pairs_sha256": locked["pairs_sha256"],
              "paired_comparisons": comparisons, "per_task": details, "test_authorization": False,
              "primary_checkpoint": 174, "automatic_promotion": False}
    with (args.runs / "comparison.json").open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps({"metrics": metrics, "paired_comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
