#!/usr/bin/env python3
"""Run all frozen PRM comparison groups, independent reloads and shared dev scoring."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

GROUPS = ("common480-legacy", "common480-causal", "full693-causal")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "runtime", "evaluation", "output", "lock-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    source = Path(__file__).resolve().parents[1]
    trainer = source / "scripts/train_prm_controlled.py"
    scorer = source / "scripts/score_prefix_value_prm.py"
    plan = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PYTHONPATH": str(args.runtime / "src"),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    locks = []
    def status(stage, **extra):
        tmp = args.output / "status.tmp"
        tmp.write_text(json.dumps({"stage": stage, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}))
        tmp.replace(args.output / "status.json")
    def command(name, argv):
        (args.output / (name + ".command.json")).write_text(json.dumps({"argv": list(map(str, argv)),
                                    "cwd": str(args.runtime), "source_commit": plan["source_commit"]}, indent=2))
        with (args.output / (name + ".log")).open("xb") as log:
            subprocess.run(list(map(str, argv)), cwd=args.runtime, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    try:
        for name in ("gpu-training.lock", "fp32-validation.lock"):
            handle = (args.lock_dir / name).open("a")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(handle)
        actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if actual != plan["source_commit"]:
            raise ValueError("Controller source differs from preregistration")
        if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain",
                                    "--untracked-files=no"], text=True).strip():
            raise ValueError("Controller source has tracked modifications")
        files = {side: args.evaluation / "locked-inputs" / (side + ".samples.jsonl")
                 for side in ("target", "alternative")}
        files["natural"] = args.evaluation / "primary-b1.jsonl"
        eval_hashes = {side: sha(path) for side, path in files.items()}
        (args.output / "evaluation-inputs.json").write_text(json.dumps({
            "inputs": {side: {"path": str(path), "sha256": eval_hashes[side]} for side, path in files.items()},
            "pairs_sha256": sha(args.evaluation / "primary-pairs.jsonl"),
            "scope": "already revealed dev64, diagnostic only", "test_authorization": False}, indent=2))
        initial_hash = None
        # Finish every training group before inspecting evaluation scores.
        for group in GROUPS:
            status("training", group=group)
            command(group + "-train", [sys.executable, "-u", trainer, "train", "--protocol", args.protocol,
                                      "--group", group, "--output", args.output / group])
            run = json.loads((args.output / group / "run.json").read_text())
            if initial_hash is None:
                initial_hash = run["initial_trainable_sha256"]
            elif run["initial_trainable_sha256"] != initial_hash:
                raise ValueError("Groups did not start from identical trainable parameters")
        for group in GROUPS:
            checkpoint = args.output / group / "step-174"
            contract = checkpoint.with_name("step-174-scoring-contract.json")
            status("independent_reload", group=group)
            command(group + "-reload", [sys.executable, "-u", trainer, "reload",
                        "--config", plan["inputs"]["config"]["path"], "--checkpoint", checkpoint,
                        "--reference", args.output / group / "checkpoint-reference.json",
                        "--output", args.output / (group + "-reload.json")])
            for side, input_path in files.items():
                if sha(input_path) != eval_hashes[side]:
                    raise ValueError("Frozen evaluation input changed")
                status("scoring", group=group, side=side)
                output = args.output / (group + "-" + side + "-scores.json")
                command(group + "-" + side, [
                    sys.executable, "-u", scorer, "--source-commit", plan["runtime_commit"],
                    "--config", plan["inputs"]["config"]["path"], "--checkpoint", checkpoint,
                    "--scoring-contract", contract, "--scoring-contract-sha256", sha(contract),
                    "--output", output, "--device", "cuda",
                    "--rollout" if side == "natural" else "--samples", input_path,
                    "--policy-context-length", "2048", "--policy-max-new-tokens", "128"])
        status("summarizing")
        command("summary", [sys.executable, source / "scripts/summarize_prm_controlled.py",
                            "--evaluation", args.evaluation, "--runs", args.output])
        status("complete")
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise
    finally:
        for handle in reversed(locks):
            handle.close()


if __name__ == "__main__":
    main()
