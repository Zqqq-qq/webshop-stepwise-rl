#!/usr/bin/env python3
"""Independently reload a completed PPO engineering checkpoint and replay its saved turn."""
import argparse
import json
from pathlib import Path

import torch
from peft import get_peft_model_state_dict

from webshop_lab.common import file_hash
from webshop_lab.model import load
from webshop_lab.ppo import replay, tensor_digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError("Verification must not overwrite evidence")
    read = lambda name: json.loads((args.run / name).read_text())
    meta, summary, expected = read("run.meta.json"), read("summary.json"), read("reload-reference.json")
    if file_hash(args.run / "reload-reference.json") != summary["reload_reference_sha256"]:
        raise ValueError("Saved replay reference changed")
    cfg = meta["config"]
    if cfg["policy_dtype"] != "float32" or cfg["load_in_4bit"]:
        raise ValueError("Expected the pinned FP32 policy")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # load(training=False) attaches the requested adapter itself.
    reload_cfg = dict(cfg, adapter=str(args.run / "adapter"))
    model, tokenizer, _ = load(reload_cfg, training=False, dtype=torch.float32)
    model.eval()
    critic = torch.nn.Linear(model.config.hidden_size, 1, device=model.device, dtype=torch.float32)
    critic.load_state_dict(torch.load(args.run / "critic.pt", weights_only=True, map_location=model.device))
    if (tensor_digest(get_peft_model_state_dict(model)) != summary["actor_after"]
            or tensor_digest(critic.state_dict()) != summary["critic_after"]):
        raise ValueError("Reloaded actor or critic parameters differ")
    turn = read("episodes.json")[0]["turns"][0]
    with torch.no_grad():
        logprobs, value = replay(model, critic, turn)
    reference = torch.tensor(expected["logprobs"], device=logprobs.device)
    torch.testing.assert_close(logprobs, reference, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(value, torch.tensor(expected["value"], device=value.device), atol=1e-5, rtol=1e-5)
    result = {"verifier_sha256": file_hash(Path(__file__)),
              "independent_process_reload": True,
              "actor_digest_match": True, "critic_digest_match": True,
              "logprob_max_abs_error": float((logprobs-reference).abs().max()),
              "value_abs_error": abs(float(value)-expected["value"]),
              "run_id": meta["run_id"], "reference_sha256": summary["reload_reference_sha256"]}
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
