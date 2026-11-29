#!/usr/bin/env python3
"""Freeze and train three PRM comparisons with identical operators and update budgets."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time

from prm_prefix_value_support import file_sha, make_contract
from webshop_lab.prm.config import load_config

GROUPS = ("common480-legacy", "common480-causal", "full693-causal")
RUNTIME = "d25e6164894c87fdea796bb73e3ee546807483d8"


def write_new(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.write("\n")


def fixed_batches(rows, updates, batch_size):
    if not rows or type(updates) is not int or updates < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Nonempty data and positive integer budgets required")
    for step in range(updates):
        yield [rows[(step * batch_size + i) % len(rows)] for i in range(batch_size)]


def crop_legacy_prefix(encoded, turn):
    if type(turn) is not int or not 0 <= turn < len(encoded["turn_end_indices"]):
        raise ValueError("Invalid legacy turn")
    # Include the old template's trailing newline; exclude all future user/assistant tokens.
    stop = encoded["turn_end_indices"][turn] + 2
    result = copy.deepcopy(encoded)
    for key in ("input_ids", "attention_mask", "assistant_mask"):
        result[key] = result[key][:stop]
    for key in ("assistant_spans", "turn_end_indices", "turn_mask"):
        result[key] = result[key][:turn + 1]
    result.pop("terminal_reward", None)
    return result


def source_commit():
    return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[1]),
                                    "rev-parse", "HEAD"], text=True).strip()


def prepare(args):
    from transformers import AutoTokenizer
    from run_prefix_value_prm_ablation import encode_rows
    from train_arm4_expansion import encode_training, frozen_data, B1_SHA, BASE_SHA, REVISION

    cfg = load_config(args.config)
    if (cfg.schema_version != "prm-qwen-config-v2" or cfg.initialization != "sft_b1"
            or cfg.policy_dtype != "float32" or cfg.load_in_4bit or cfg.max_length != 2048
            or cfg.revision != REVISION or cfg.base_weights_sha256 != BASE_SHA
            or cfg.sft_adapter_files_sha256.get("adapter_model.safetensors") != B1_SHA):
        raise ValueError("Use the frozen FP32 B1 Arm4 configuration")
    inventory, rows = frozen_data(args.raw_rollouts, args.inventory)
    if file_sha(args.fit501) != inventory["sources"]["fit501_sha256"]:
        raise ValueError("Legacy fit501 source changed")
    old_rows = [json.loads(line) for line in args.fit501.read_text().splitlines() if line.strip()]
    old_by_id = {row["task_id"]: row for row in old_rows}
    common = [(task, row) for task, row in rows if task in old_by_id]
    if len(common) != 480 or len(rows) != 693:
        raise ValueError("Frozen common/full sample counts changed")
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer, local_files_only=True)
    causal = encode_training(tokenizer, rows, inventory)
    causal_by_id = {row[0]: row for row in causal}
    legacy, rejected = encode_rows(tokenizer, [old_by_id[task] for task, _ in common],
                                   cfg.max_length, True, attach_asin_context=True)
    if rejected or len(legacy) != 480:
        raise ValueError("Legacy common coverage changed")
    legacy = [(task, encoded["terminal_reward"],
               [crop_legacy_prefix(encoded, turn) for turn in range(len(encoded["turn_end_indices"]))])
              for task, encoded, _ in legacy]
    common_causal = [causal_by_id[task] for task, _, _ in legacy]
    changed_tasks = changed_prefixes = 0
    for old, new in zip(legacy, common_causal):
        if old[:2] != new[:2] or len(old[2]) != len(new[2]):
            raise ValueError("Common targets or prefix coverage differ")
        differences = sum(a["input_ids"] != b["input_ids"] for a, b in zip(old[2], new[2]))
        changed_tasks += bool(differences)
        changed_prefixes += differences
    if (changed_tasks, changed_prefixes, sum(len(row[2]) for row in legacy)) != (102, 387, 1899):
        raise ValueError("Encoding difference no longer matches the recorded audit")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = {}
    for name, path in (("raw", args.raw_rollouts), ("inventory", args.inventory),
                       ("fit501", args.fit501), ("config", args.config)):
        inputs[name] = {"path": str(path.resolve()), "sha256": file_sha(path)}
    groups = {}
    for name, data in zip(GROUPS, (legacy, common_causal, causal)):
        path = args.output / (name + ".json")
        write_new(path, data)
        groups[name] = {"encoded_path": str(path.resolve()), "encoded_sha256": file_sha(path),
                        "trajectories": len(data), "prefixes": sum(len(row[2]) for row in data),
                        "ordered_task_ids": [row[0] for row in data],
                        "presentations": 1392, "effective_passes": 1392 / len(data)}
    write_new(args.output / "protocol.json", {
        "schema": "prm-encoding-data-controlled-v1", "source_commit": source_commit(),
        "runtime_commit": RUNTIME, "inputs": inputs, "groups": groups,
        "seed": 42, "updates": 174, "batch_size": 8, "checkpoints": [87, 174],
        "ordering": "frozen693 order; common groups filter it identically; cycle at pool end",
        "loss": "equal trajectory mean of per-prefix terminal-return MSE",
        "operator": "independent prefix forwards; recursive train; identical in all groups",
        "initialization": "same B1 adapter plus zero score head; independent build per group",
        "head_lr": 2e-5, "lora_lr": 2e-4, "weight_decay": 0.01,
        "schedule": "cosine_lr_multiplier over the same 174 updates",
        "precision": "float32; autocast disabled; TF32 disabled",
        "encoding_audit": {"common_tasks": 480, "common_prefixes": 1899,
                           "changed_tasks": changed_tasks, "changed_prefixes": changed_prefixes},
        "evaluation": {"primary_checkpoint": 174, "interim_checkpoint": "87 diagnostic only",
                       "data": "already revealed dev64 natural and same-page pairs; diagnostic only",
                       "metrics": ["36 contrast direction accuracy", "mean signed click margin",
                                   "paired64 total MSE", "natural64 total MSE", "branch gap compression"],
                       "selection": "report all three; no automatic promotion or PPO launch"},
        "test_authorization": False,
    })
    print(json.dumps({"protocol": str(args.output / "protocol.json"), "groups": {
        name: {k: value for k, value in group.items() if k in ("trajectories", "prefixes")}
        for name, group in groups.items()}}), flush=True)


def train(args):
    import torch
    from train_arm4_expansion import train_update
    from webshop_lab.prm.model_core import save_prm
    from webshop_lab.prm.runtime import build_prm, finalize_manifest, write_json
    from webshop_lab.prm.train import cosine_lr_multiplier

    plan = json.loads(args.protocol.read_text())
    if plan["schema"] != "prm-encoding-data-controlled-v1" or plan["test_authorization"]:
        raise ValueError("Unexpected experiment protocol")
    if source_commit() != plan["source_commit"]:
        raise ValueError("Training source differs from the frozen plan")
    runtime_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if runtime_commit != plan["runtime_commit"]:
        raise ValueError("Run from the original pinned runtime worktree")
    for item in plan["inputs"].values():
        if file_sha(Path(item["path"])) != item["sha256"]:
            raise ValueError("A frozen input changed")
    group = plan["groups"][args.group]
    path = Path(group["encoded_path"])
    if file_sha(path) != group["encoded_sha256"]:
        raise ValueError("Encoded training payload changed")
    episodes = json.loads(path.read_text())
    cfg = load_config(plan["inputs"]["config"]["path"])
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(plan["seed"])
    torch.manual_seed(plan["seed"])
    torch.cuda.manual_seed_all(plan["seed"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer, identity, _ = build_prm(cfg, None, "cuda", True)
    model.train()
    from probe_arm4_training_mode import digest, modes, trainable_state
    write_new(args.output / "run.json", {
        "group": args.group, "protocol_sha256": file_sha(args.protocol),
        "source_commit": source_commit(), "runtime_identity": identity,
        "initial_trainable_sha256": digest(trainable_state(model)), "training_modes": modes(model)})
    head = [p for n, p in model.named_parameters() if n.startswith("score_head.") and p.requires_grad]
    lora = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
    rates = (plan["head_lr"], plan["lora_lr"])
    optimizer = torch.optim.AdamW([{"params": head, "lr": rates[0]},
                                   {"params": lora, "lr": rates[1]}], weight_decay=plan["weight_decay"])
    with (args.output / "updates.jsonl").open("x") as log:
        for index, batch in enumerate(fixed_batches(episodes, plan["updates"], plan["batch_size"])):
            scale = cosine_lr_multiplier(index, plan["updates"])
            for param_group, rate in zip(optimizer.param_groups, rates):
                param_group["lr"] = rate * scale
            torch.cuda.synchronize()
            begin = time.monotonic()
            with torch.autocast("cuda", enabled=False):
                result = train_update(model, tokenizer, "cuda", batch, optimizer)
            torch.cuda.synchronize()
            result.update(step=index + 1, seconds=time.monotonic() - begin,
                          task_ids=[row[0] for row in batch],
                          prefixes=sum(len(row[2]) for row in batch),
                          input_tokens=sum(len(prefix["input_ids"]) for row in batch for prefix in row[2]))
            log.write(json.dumps(result, allow_nan=False) + "\n")
            log.flush()
            print(json.dumps(result), flush=True)
            if index + 1 in plan["checkpoints"]:
                checkpoint = args.output / f"step-{index + 1}"
                save_prm(model, checkpoint, identity)
                write_json(checkpoint / "config.json", cfg.to_dict())
                write_json(checkpoint / "training-summary.json", {
                    "group": args.group, "updates": index + 1,
                    "protocol_sha256": file_sha(args.protocol),
                    "presentations": (index + 1) * plan["batch_size"], "test_authorization": False})
                finalize_manifest(checkpoint)
                contract = checkpoint.with_name(checkpoint.name + "-scoring-contract.json")
                write_json(contract, make_contract(checkpoint))
    prefixes = [episodes[0][2][0], episodes[-1][2][-1]]
    write_new(args.output / "checkpoint-reference.json", {
        "prefixes": prefixes, "predictions": predict_reference(model, tokenizer, prefixes)})
    write_new(args.output / "completion.json", {"updates": plan["updates"], "exit": "complete"})


def predict_reference(model, tokenizer, examples):
    import torch
    from webshop_lab.prm.runtime import tensor_batch
    model.eval()
    result = []
    with torch.no_grad():
        for prefix in examples:
            batch = tensor_batch([prefix], tokenizer.pad_token_id, "cuda", False)
            result.append(float(model(**batch)["step_scores"][0, -1]))
    return result


def reload_checkpoint(args):
    import torch
    from webshop_lab.prm.runtime import build_prm
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reference = json.loads(args.reference.read_text())
    model, tokenizer, _, _ = build_prm(load_config(args.config), args.checkpoint, "cuda", False)
    values = predict_reference(model, tokenizer, reference["prefixes"])
    if len(values) != len(reference["predictions"]):
        raise ValueError("Checkpoint reference coverage changed")
    error = max(abs(a - b) for a, b in zip(values, reference["predictions"]))
    if error > 1e-5:
        raise ValueError(f"Independent checkpoint reload differs: {error}")
    write_new(args.output, {"reference_match": True, "max_abs_error": error,
                           "reference_sha256": file_sha(args.reference), "predictions": values})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("raw-rollouts", "inventory", "fit501", "config", "output"):
        prep.add_argument("--" + name, required=True, type=Path)
    trainer = commands.add_parser("train")
    trainer.add_argument("--protocol", type=Path, required=True)
    trainer.add_argument("--group", choices=GROUPS, required=True)
    trainer.add_argument("--output", type=Path, required=True)
    reload = commands.add_parser("reload")
    for name in ("checkpoint", "config", "reference", "output"):
        reload.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "reload": reload_checkpoint}[args.command](args)


if __name__ == "__main__":
    main()
