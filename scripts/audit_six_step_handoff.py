"""Freeze Qiu's historical 32-task baseline before the six-step results arrive."""
import argparse
import csv
import io
import json
from pathlib import Path
from audit_prm_hidden_results import verified_archive, load_json, sha
from evaluate_ppo_six_vs_three import VAL_SHA, summary, success, reward, paired_interval

SHA='186574d9c71e9b9eaf3e96b37324e9feaba6bd60adff5ee5115a04af498e9e76'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','output','cohort-csv'):p.add_argument('--'+name,required=True)
    args=p.parse_args()
    if Path(args.output).exists() or Path(args.cohort_csv).exists():p.error('Outputs must be new')
    files,checks=verified_archive(args.archive,SHA)
    assert sha(files['val_ids.json'])==VAL_SHA
    ids=load_json(files['val_ids.json']);assert len(ids)==160
    runs={};metas={}
    for name,label in [('b1','b1'),('three','neural_potential-seed43')]:
        raw=files['reference-rollouts/'+label+'.val.jsonl']
        rows=[load_json(r) for r in raw.splitlines() if r]
        meta=load_json(files['reference-rollouts/'+label+'.val.meta.json'])
        assert [r['task_id'] for r in rows]==ids and meta['selected_ids']==ids
        assert meta['ids_sha256']==VAL_SHA
        assert all(r['run_id']==meta['run_id'] for r in rows)
        assert meta['precision']['selected_load_dtype']=='torch.float32'
        assert meta['config']['max_steps']==10 and meta['config']['max_new_tokens']==128
        assert meta['config']['context_length']==2048 and meta['config']['temperature']==0
        assert all(r['goal_fingerprint']==meta['config']['goal_fingerprint'] for r in rows)
        runs[name]=rows;metas[name]=dict(run_id=meta['run_id'],jsonl_sha256=sha(raw),
            meta_sha256=sha(files['reference-rollouts/'+label+'.val.meta.json']))
    prior=list(csv.DictReader(io.StringIO(files['b1-late-full-32-prior-diagnostic.csv'].decode())))
    prior_by_id={int(r['task_id']):r for r in prior}
    cohort=[]
    for b,a in zip(runs['b1'],runs['three']):
        if not success(b) or len(b['steps'])<4:continue
        record=prior_by_id[b['task_id']]
        assert int(record['b1_turns'])==len(b['steps'])
        assert int(record['old_5060ti_ppo3_turns'])==len(a['steps'])
        assert float(record['old_5060ti_ppo3_terminal_reward'])==reward(a)
        assert (record['old_5060ti_ppo3_purchase']=='True')==a['done']
        cohort.append(dict(task_id=b['task_id'],b1_steps=len(b['steps']),historical_three_steps=len(a['steps']),
            historical_three_purchase=a['done'],historical_three_return=reward(a),
            historical_three_full=success(a),early_purchase=bool(a['done'] and len(a['steps'])<=3),
            early_partial_purchase=bool(a['done'] and len(a['steps'])<=3 and not success(a)),
            formal_three_return='',six_return='',formal_three_steps='',six_steps=''))
    assert len(cohort)==32 and {r['task_id'] for r in cohort}==set(prior_by_id)
    identity=load_json(files['identity.json'])
    assert sha(files['policy-3step-seed43/adapter/adapter_model.safetensors'])==identity['adapter_sha256']
    output=dict(scope='Historical 5060Ti handoff only; not the forthcoming same-device formal comparison',
        archive_sha256=SHA,verified_payloads=len(checks),val_ids_sha256=VAL_SHA,runs=metas,
        policies={k:summary(v) for k,v in runs.items()},cohort32=dict(count=32,task_ids=[r['task_id'] for r in cohort],
            early_purchase=sum(r['early_purchase'] for r in cohort),
            early_partial_purchase=sum(r['early_partial_purchase'] for r in cohort),
            full_reward=sum(r['historical_three_full'] for r in cohort)),
        historical_three_minus_b1=dict(mean_return=paired_interval([reward(a)-reward(b) for b,a in zip(runs['b1'],runs['three'])]),
            success_rate=paired_interval([success(a)-success(b) for b,a in zip(runs['b1'],runs['three'])])),
        task104=next(r for r in cohort if r['task_id']==104),
        limitations=['No actual generated token IDs in these historical rollouts; totals remain null',
                     'No six-step or formal 4060/fallback paired evaluation supplied yet'],
        test_authorization=False)
    for comparison in output['historical_three_minus_b1'].values():
        comparison['direction']='historical three minus B1'
    with Path(args.output).open('x',encoding='utf-8',newline='\n') as f:json.dump(output,f,indent=2);f.write('\n')
    with Path(args.cohort_csv).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cohort[0]),lineterminator=chr(10));w.writeheader();w.writerows(cohort)
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
