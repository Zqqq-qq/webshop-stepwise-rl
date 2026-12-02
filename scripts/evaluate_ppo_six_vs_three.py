"""Qiu's fixed-val paired six-vs-three-step policy evaluation, no model execution."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random

VAL_SHA='45440d724b33e69e13916d0adbe243cc63ce3bd67677b8220feff9f30b866c36'


def load_rows(path, ids):
    rows=[json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
    if [r['task_id'] for r in rows]!=ids or len(set(ids))!=len(ids):
        raise ValueError('Missing/duplicate/reordered tasks relative to frozen val')
    for r in rows:
        y=r['final_reward']
        if type(y) not in (int,float) or not math.isfinite(y) or not 0<=y<=1 or type(r['done']) is not bool:
            raise ValueError('Invalid outcome')
        if r['termination']=='context_limit':
            if r['done'] or y!=0 or not isinstance(r.get('context_error'),str) or not r['context_error'].strip():
                raise ValueError('Malformed context-limit failure')
        elif not r['steps'] or r['termination'] not in ('purchase','max_steps'):
            raise ValueError('Technical/empty trajectory cannot be silently pooled')
        if r['done']!=(r['termination']=='purchase'): raise ValueError('Purchase/done mismatch')
    return rows


def reward(row): return row['final_reward'] if row['done'] else 0.
def success(row): return int(row['done'] and reward(row)>=1-1e-6)


def paired_interval(deltas, repeats=2000):
    rng=random.Random(42)
    draws=sorted(sum(rng.choices(deltas,k=len(deltas)))/len(deltas) for _ in range(repeats))
    def quantile(p):
        at=(len(draws)-1)*p;lo=math.floor(at);hi=math.ceil(at)
        return draws[lo]+(draws[hi]-draws[lo])*(at-lo)
    return dict(observed_delta=sum(deltas)/len(deltas),ci95=[quantile(.025),quantile(.975)],
                resamples=repeats,seed=42,unit='paired task',direction='six minus three')


def summary(rows):
    known_tokens=0;known_turns=0;turns=sum(len(r['steps']) for r in rows)
    for row in rows:
        for step in row['steps']:
            tokens=step.get('response_token_ids')
            if tokens is None: continue
            if not isinstance(tokens,list) or any(type(t) is not int or t<0 for t in tokens):
                raise ValueError('Invalid generated token IDs')
            known_tokens+=len(tokens);known_turns+=1
    return dict(tasks=len(rows),full_reward_successes=sum(map(success,rows)),
        success_rate=sum(map(success,rows))/len(rows),mean_environment_return=sum(map(reward,rows))/len(rows),
        generated_action_turns=turns,context_limit_tasks=sum(r['termination']=='context_limit' for r in rows),
        generated_tokens=known_tokens if known_turns==turns else None,
        known_token_subtotal=known_tokens,token_count_covered_turns=known_turns,total_turns=turns)


def cohort_table(b1,three,six):
    output=[]
    for baseline,a,b in zip(b1,three,six):
        if not success(baseline) or len(baseline['steps'])<4: continue
        output.append(dict(task_id=baseline['task_id'],b1_steps=len(baseline['steps']),
            three_steps=len(a['steps']),six_steps=len(b['steps']),
            three_return=reward(a),six_return=reward(b),three_full=success(a),six_full=success(b),
            three_early_purchase=bool(a['done'] and len(a['steps'])<=3),
            six_early_purchase=bool(b['done'] and len(b['steps'])<=3)))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('ids','b1','three','six','output','cohort-csv'):p.add_argument('--'+key,required=True)
    args=p.parse_args()
    if Path(args.output).exists() or Path(args.cohort_csv).exists():p.error('Outputs must be new')
    raw=Path(args.ids).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=VAL_SHA:raise ValueError('Frozen val160 SHA mismatch')
    ids=json.loads(raw)
    if len(ids)!=160:raise ValueError('Expected 160 tasks')
    rows={name:load_rows(getattr(args,name),ids) for name in ('b1','three','six')}
    if len({r['goal_fingerprint'] for group in rows.values() for r in group})!=1:
        raise ValueError('Mixed environment mappings within or across runs')
    for index in range(160):
        if len({rows[name][index]['goal_fingerprint'] for name in rows})!=1:
            raise ValueError('Environment mapping differs')
    cohort=cohort_table(rows['b1'],rows['three'],rows['six'])
    if len(cohort)!=32:raise ValueError('B1 cohort differs from announced 32; investigate identity before reporting')
    output=dict(scope='Historical val160; single seed43 paired comparison, test frozen',
        inputs_sha256={k:hashlib.sha256(Path(getattr(args,k)).read_bytes()).hexdigest() for k in ('ids','b1','three','six')},
        policies={name:summary(value) for name,value in rows.items()},
        mean_return_difference=paired_interval([reward(b)-reward(a) for a,b in zip(rows['three'],rows['six'])]),
        success_rate_difference=paired_interval([success(b)-success(a) for a,b in zip(rows['three'],rows['six'])]),
        cohort32=dict(count=32,three_early_purchases=sum(r['three_early_purchase'] for r in cohort),
            six_early_purchases=sum(r['six_early_purchase'] for r in cohort),
            three_full=sum(r['three_full'] for r in cohort),six_full=sum(r['six_full'] for r in cohort),
            full_gained=sum(not r['three_full'] and r['six_full'] for r in cohort),
            full_lost=sum(r['three_full'] and not r['six_full'] for r in cohort)),
        limitations=['Verify metadata/config/checkpoint/device/source parity separately',
                     'Token totals remain null unless every action has original response_token_ids; no text retokenization'],
        test_authorization=False)
    with Path(args.output).open('x',encoding='utf-8',newline='\n') as f:json.dump(output,f,indent=2);f.write('\n')
    with Path(args.cohort_csv).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cohort[0]),lineterminator=chr(10));w.writeheader();w.writerows(cohort)


if __name__=='__main__':main()
