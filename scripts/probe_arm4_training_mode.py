#!/usr/bin/env python3
"""Compare recorded Arm 4 training modes on identical frozen prefix inputs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

import torch

from webshop_lab.prm.config import load_config
from webshop_lab.prm.model_core import save_prm
from webshop_lab.prm.runtime import build_prm, tensor_batch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def trainable_state(model):
    return {name: value.detach().cpu().clone()
            for name, value in model.named_parameters() if value.requires_grad}


def digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode())
        result.update(value.contiguous().numpy().tobytes())
    return result.hexdigest()


def modes(model):
    decoder = model.backbone.get_base_model().model
    dropouts = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    return {
        "model_training": model.training,
        "backbone_training": model.backbone.training,
        "decoder_training": decoder.training,
        "all_layers_training": all(layer.training for layer in decoder.layers),
        "dropout_modules": len(dropouts),
        "training_dropout_modules": sum(m.training for m in dropouts),
        "gradient_checkpointing_configured": decoder.gradient_checkpointing,
    }


def predict(model, tokenizer, episodes):
    flags = [(module, module.training) for module in model.modules()]
    model.eval()
    values = []
    with torch.no_grad():
        for task, _, prefixes in episodes:
            for index, prefix in enumerate(prefixes):
                batch = tensor_batch([prefix], tokenizer.pad_token_id, "cuda", False)
                value = float(model(**batch)["step_scores"][0, -1])
                values.append({"task_id": task, "prefix_index": index, "value": value})
    for module, training in flags:
        module.training = training
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("legacy", "fixed"), required=True)
    parser.add_argument("--training-script", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = json.loads(args.samples.read_text())
    episodes = [(case["task_id"], case["target"], case["prefixes"]) for case in data["cases"]]
    assert data["updates"] == 2 and data["seed"] == 42
    spec = importlib.util.spec_from_file_location("probe_training", args.training_script)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(args.training_script.parent))
    spec.loader.exec_module(module)
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    config = load_config(args.config)
    model, tokenizer, identity, _ = build_prm(config, None, "cuda", True)
    if args.mode == "fixed":
        model.train()
    state = trainable_state(model)
    initial_digest = digest(state)
    initial_predictions = predict(model, tokenizer, episodes)
    if args.reference:
        reference = json.loads(args.reference.read_text())
        assert reference["initial_trainable_sha256"] == initial_digest
        assert reference["initial_predictions"] == initial_predictions
        assert reference["samples_sha256"] == sha(args.samples)
    head = [p for name, p in model.named_parameters() if name.startswith("score_head.") and p.requires_grad]
    lora = [p for name, p in model.named_parameters() if "lora_" in name and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": head, "lr": 2e-5},
                                   {"params": lora, "lr": 2e-4}], weight_decay=0.01)
    report = {
        "mode": args.mode, "samples_sha256": sha(args.samples),
        "training_script_sha256": sha(args.training_script),
        "probe_script_sha256": sha(Path(__file__)),
        "runtime_identity": identity, "initial_modes": modes(model),
        "initial_trainable_sha256": initial_digest,
        "initial_predictions": initial_predictions, "updates": [],
        "test_authorization": False,
    }
    decoder = model.backbone.get_base_model().model
    calls = [0]
    def count_forward(_module, _args):
        calls[0] += 1
    hook = decoder.layers[0].register_forward_pre_hook(count_forward)
    try:
        for step in range(2):
            calls[0] = 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            record = module.train_update(model, tokenizer, "cuda", episodes, optimizer)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            record.update(
                step=step + 1, wall_seconds=elapsed,
                first_decoder_layer_forward_calls=calls[0],
                expected_primary_forwards=sum(len(x[2]) for x in episodes),
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                modes=modes(model),
            )
            gradients = {name: parameter.grad.detach().cpu().clone()
                         for name, parameter in model.named_parameters()
                         if parameter.requires_grad and parameter.grad is not None}
            torch.save(gradients, args.output / f"step-{step+1}-gradients.pt")
            record["gradient_sha256"] = digest(gradients)
            report["updates"].append(record)
            print(json.dumps(record), flush=True)
    finally:
        hook.remove()
    after = trainable_state(model)
    report["final_trainable_sha256"] = digest(after)
    report["final_predictions"] = predict(model, tokenizer, episodes)
    torch.save(after, args.output / "final-trainable.pt")
    save_prm(model, args.output / "checkpoint", identity)
    write(args.output / "report.json", report)
    print(json.dumps({"mode": args.mode, "report": str(args.output / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
