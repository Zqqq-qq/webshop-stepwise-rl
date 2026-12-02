#!/usr/bin/env python3
"""Freeze and execute full522 terminal versus neural-potential PPO, seeds42/43."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from webshop_lab.common import file_hash, git_head, read_json, write_json
ARMS=("terminal","neural_potential")


def arm_config(base, seed, arm):
    if arm not in ARMS:
        raise ValueError("Unknown comparison arm")
    cfg=dict(base,seed=seed,reward_mode=arm)
    if arm=="terminal":
        cfg={k:v for k,v in cfg.items() if not k.startswith("prm_") and k!="reward_scheme_version"}
    return cfg


def audit_rewards(episodes):
    for ep in episodes:
        expected=ep["environment_final_score"] if ep["purchase_completed"] else 0.0
        actual=math.fsum(t["reward"] for t in ep["turns"])
        if not math.isclose(actual,expected,abs_tol=1e-9) or ep["terminal_reward"]!=expected:
            raise ValueError("Episode learning reward differs from environment return")


def prepare(args,source):
    root=args.output
    if root.exists():
        raise ValueError("Use a fresh output directory")
    frozen=source/"results/full-pool-neural-ppo-v2-candidate"
    manifest=read_json(frozen/"manifest.json")
    if file_hash(args.goal_map)!=manifest["goal_map_sha256"]:
        raise ValueError("Goal map changed")
    spec=importlib.util.spec_from_file_location("frozen_batches",source/"results/full-pool-neural-ppo-v1/prepare_batches.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.prepare(root/"batches",frozen)
    base=read_json(args.base_config)
    if base["reward_mode"]!="neural_potential" or base["reward_scheme_version"]!="neural-terminal-potential-v1":
        raise ValueError("Use the verified neural potential engineering configuration")
    base.update(manifest["training"])
    base["reward_mode"]="neural_potential"
    configs={}
    for seed in (42,43):
        for arm in ARMS:
            name=f"{arm}-seed{seed}"
            path=root/(name+".config.json")
            write_json(path,arm_config(base,seed,arm))
            configs[name]={"path":str(path),"sha256":file_hash(path)}
    for key in ("prm_config","prm_scoring_contract"):
        if file_hash(base[key])!=base[key+"_sha256"]:
            raise ValueError("Frozen scorer config/contract changed")
    if file_hash(Path(base["prm_checkpoint"])/"prm-manifest.json")!=base["prm_manifest_sha256"]:
        raise ValueError("Frozen scorer checkpoint changed")
    plan={"schema":"full522-neural-terminal-potential-v1","source_commit":git_head(),
          "schedule_source":"1089be9185ae8afdf62b1fe59610203ed5eb6be4",
          "manifest_sha256":file_hash(frozen/"manifest.json"),
          "configs":configs,"budget":manifest["budget"],"evaluation":manifest["evaluation"],
          "goal_map":str(args.goal_map),"goal_map_sha256":file_hash(args.goal_map),
          "batch_index_sha256":file_hash(root/"batches/batch-index.json"),
          "arms":list(ARMS),"seeds":[42,43],"test_authorization":False,
          "selection":"final update131 only; no early result based selection",
          "scope":"full frozen522 pool once per seed/arm, training turn cap3, evaluation turn cap10",
          "visibility":"val160 already used historically and B1 SFT exposure retained; no fresh test claim",
          "primary":"paired mean environment-return difference, task-cluster bootstrap across both seeds",
          "secondary":"full reward success difference; report per seed and B1 reference"}
    write_json(root/"protocol.json",plan)
    print(json.dumps({"prepared":str(root),"budget":plan["budget"]}),flush=True)


def execute(args,source):
    root=args.output;plan=read_json(root/"protocol.json")
    if git_head()!=plan["source_commit"] or subprocess.check_output(["git","status","--porcelain"],text=True).strip():
        raise ValueError("Execution source must be clean and match frozen protocol")
    if file_hash(root/"batches/batch-index.json")!=plan["batch_index_sha256"]:
        raise ValueError("Batch index changed")
    if file_hash(args.goal_map)!=plan["goal_map_sha256"]:
        raise ValueError("Goal map changed")
    index=read_json(root/"batches/batch-index.json")
    env={**os.environ,"PYTHONPATH":str(source/"src"),"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
    locks=[]
    def status(stage,**fields):
        write_json(root/"status.json",{"stage":stage,"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**fields})
    def command(label,argv):
        write_json(root/(label+".command.json"),{"argv":list(map(str,argv)),"cwd":str(source)})
        with (root/(label+".log")).open("xb") as log:
            subprocess.run(list(map(str,argv)),cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    def driver(module,values):
        return [sys.executable,"-u","-c",
          'import torch; from argparse import Namespace; from '+module+' import run; '
          'torch.set_float32_matmul_precision("highest"); torch.backends.cuda.matmul.allow_tf32=False; '
          'torch.backends.cudnn.allow_tf32=False; run(Namespace(**'+repr(values)+'))']
    try:
        for filename in ("gpu-training.lock","fp32-validation.lock"):
            h=(Path("/root/webshop-main/artifacts")/filename).open("a")
            fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
        for seed in (42,43):
            for arm in ARMS:
                name=f"{arm}-seed{seed}";config=plan["configs"][name]
                if file_hash(config["path"])!=config["sha256"]:
                    raise ValueError("Arm configuration changed")
                parent=None
                for row in index[str(seed)]:
                    step=row["update"];ids=root/"batches"/row["path"]
                    if file_hash(ids)!=row["sha256"]:
                        raise ValueError("Per-update task IDs changed")
                    out=root/name/f"update-{step:03d}"
                    status("training",chain=name,update=step,total_updates_per_chain=131)
                    values={"config":config["path"],"ids":str(ids),"split_dir":str(source/"results/env-2026-11-17"),
                            "goal_map":str(args.goal_map),"output":str(out),"resume":str(parent) if parent else None}
                    command(name+f"-update-{step:03d}",driver("webshop_lab.ppo",values))
                    summary=read_json(out/"summary.json")
                    if summary["cumulative_updates"]!=step or not summary["same_process_reload"]:
                        raise ValueError("Optimizer continuity or checkpoint reload failed")
                    audit_rewards(read_json(out/"episodes.json"))
                    parent=out
                status("independent_reload",chain=name)
                command(name+"-reload",[sys.executable,source/"scripts/verify_ppo_checkpoint.py",
                        "--run",parent,"--output",root/(name+"-reload.json")])
        # Freeze every training chain before inspecting validation outcomes.
        reference=read_json(plan["configs"]["terminal-seed42"]["path"])
        evaluations={"b1":reference}
        for name,entry in plan["configs"].items():
            cfg=read_json(entry["path"]);cfg["adapter"]=str(root/name/"update-131/adapter")
            cfg["adapter_sha256"]=file_hash(Path(cfg["adapter"])/"adapter_model.safetensors")
            evaluations[name]=cfg
        for name,cfg in evaluations.items():
            validation_path, _ = frozen_validation_ids(root, source)
            settings=plan["evaluation"]
            cfg.update({key:settings[key] for key in ("max_steps","max_new_tokens","context_length","temperature","policy_dtype","load_in_4bit")})
            cfg["seed"]=42
            config=root/(name+".eval.config.json");write_json(config,cfg)
            status("evaluating",chain=name)
            command(name+"-eval",driver("webshop_lab.rollout",{"config":str(config),
              "ids":str(validation_path),"output":str(root/(name+".val.jsonl")),"repeats":1,"limit":0}))
        status("summarizing")
        summarize(root, source)
        status("complete")
    except BaseException as exc:
        status("failed",error=repr(exc));raise
    finally:
        for h in reversed(locks):h.close()


def frozen_validation_ids(root, source):
    settings = read_json(root / "protocol.json")["evaluation"]
    path = source / settings["ids_path"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != settings["ids_sha256"]:
        raise ValueError("Frozen validation ID SHA-256 differs from protocol")
    ids = json.loads(data)
    if (not isinstance(ids, list) or len(ids) != settings["expected_tasks"] or len(ids) != 160
            or any(type(task) is not int for task in ids) or len(set(ids)) != 160):
        raise ValueError("Frozen validation task list is invalid")
    return path, ids


def summarize(root, source):
    from webshop_lab.evaluation import load_episodes, summarize_episodes, is_success, terminal_reward
    groups={"b1":load_episodes(root/"b1.val.jsonl")}
    for seed in (42,43):
        for arm in ARMS:
            name=f"{arm}-seed{seed}";groups[name]=load_episodes(root/(name+".val.jsonl"))
    _, ids = frozen_validation_ids(root, source)
    expected_sha = read_json(root / "protocol.json")["evaluation"]["ids_sha256"]
    for name, rows in groups.items():
        if [row["task_id"] for row in rows] != ids:
            raise ValueError(f"{name} evaluation IDs differ from frozen order")
        metadata = read_json(root / (name + ".val.meta.json"))
        if metadata["ids_sha256"] != expected_sha or metadata["selected_ids"] != ids:
            raise ValueError(f"{name} evaluation metadata differs from frozen IDs")

    import numpy as np

    paired={}
    for label,fn in (("environment_return",terminal_reward),("full_reward_success",is_success)):
        differences=[]
        for seed in (42,43):
            a=groups[f"terminal-seed{seed}"];b=groups[f"neural_potential-seed{seed}"]
            differences.append([float(fn(y))-float(fn(x)) for x,y in zip(a,b)])
        per_task=np.mean(differences,axis=0)
        ix=np.random.default_rng(42).integers(0,160,size=(2000,160))
        paired[label]={"mean_difference":float(per_task.mean()),
                       "ci95":np.percentile(per_task[ix].mean(axis=1),[2.5,97.5]).tolist(),
                       "per_seed_differences":[float(np.mean(d)) for d in differences]}
    write_json(root/"comparison.json",{"metrics":{name:summarize_episodes(rows) for name,rows in groups.items()},
        "neural_minus_terminal":paired,"test_authorization":False,"seeds":2,
        "scope":"historically used val160, final131 updates per chain; two seeds limit generalization"})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","execute"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--goal-map",type=Path,required=True)
    p.add_argument("--base-config",type=Path)
    args=p.parse_args();source=Path(__file__).resolve().parents[1]
    (prepare if args.action=="prepare" else execute)(args,source)

if __name__=="__main__":main()
