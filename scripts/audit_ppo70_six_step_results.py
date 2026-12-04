"""Replay the seed43 horizon comparison, including historical-baseline reuse."""
import argparse
import csv
import io
import json
from pathlib import Path

from audit_prm_hidden_results import verified_archive, load_json, sha
from audit_ppo70_final_validation import require, validate_rows
from evaluate_ppo_six_vs_three import VAL_SHA, summary, reward, success, cohort_table

ARCHIVE_SHA = 'a65e4de5a6bb452662c533349e1054dbc6a4e733501af39153d6651c07a8a5ba'
PATHS = {'b1': ('b1/b1.val', 'b1/b1.eval.config.json'),
         'three': ('three/neural_potential-seed43.val', 'three/neural_potential-seed43.eval.config.json'),
         'six': ('six/rollout', 'six/config.json')}
HISTORICAL_SHA = {'b1': '587e506482a237407816378171c8a74bc2247b12f853faabd2465a14ed7226bd',
                  'three': 'a645dbfab544daf19e71ffa6201c4be69cd38c7572fc710c2e7bccc0943f92aa'}


def token_total(audit, raw, rows):
    require(audit['source_rollout_sha256'] == sha(raw), 'Token audit bound to another rollout')
    episodes = audit['episodes']
    require([(r['task_id'], r['repeat']) for r in rows] ==
            [(r['task_id'], r['repeat']) for r in episodes], 'Token audit task order mismatch')
    total = 0
    for row, counted in zip(rows, episodes):
        counts = counted['generated_tokens_per_turn']
        require(len(counts) == len(row['steps']) and
                all(type(n) is int and 0 < n <= 128 for n in counts), 'Invalid token count/turn alignment')
        total += sum(counts)
    require(total == audit['generated_tokens'], 'Token audit total mismatch')
    return total


def interval(deltas):
    import numpy as np
    values = np.asarray(deltas, dtype=float)
    indices = np.random.default_rng(42).integers(0, len(values), (2000, len(values)))
    return dict(diff=float(values.mean()),
                ci95=np.percentile(values[indices].mean(axis=1), [2.5, 97.5]).tolist())


def audit_archive(files, checks):
    import numpy as np
    require(sha(files['val_ids.json']) == VAL_SHA, 'Frozen ID SHA mismatch')
    ids = load_json(files['val_ids.json'])
    groups, metas, identities = {}, {}, {}
    for name, (prefix, config_path) in PATHS.items():
        raw = files[prefix + '.jsonl']
        rows = [load_json(r) for r in raw.splitlines() if r.strip()]
        validate_rows(rows, ids)
        meta = load_json(files[prefix + '.meta.json'])
        config = load_json(files[config_path])
        require(sha(files[config_path]) == meta['config_sha256'] and meta['config'] == config,
                name + ': config mismatch')
        require(meta['ids_sha256'] == VAL_SHA and meta['selected_ids'] == ids,
                name + ': metadata frozen order mismatch')
        require(all(r['run_id'] == meta['run_id'] and r['goal_fingerprint'] == config['goal_fingerprint']
                    for r in rows), name + ': run/environment mismatch')
        require(meta['precision']['selected_load_dtype'] == 'torch.float32' and
                set(meta['precision']['parameter_numel_by_dtype']) == {'torch.float32'}, 'Wrong precision')
        require((config['max_steps'], config['max_new_tokens'], config['context_length'],
                 config['temperature'], config['load_in_4bit']) == (10, 128, 2048, 0, False),
                'Evaluation protocol mismatch')
        for filename, digest in meta['execution_source_sha256'].items():
            require(sha(files['evaluation-source/src/webshop_lab/' + filename]) == digest,
                    name + ': execution source mismatch')
        if name in HISTORICAL_SHA:
            require(sha(raw) == HISTORICAL_SHA[name], 'Historical original bytes differ')
        groups[name], metas[name] = rows, meta
        identities[name] = dict(run_id=meta['run_id'], jsonl_sha256=sha(raw),
                                config_sha256=sha(files[config_path]),
                                meta_sha256=sha(files[prefix + '.meta.json']),
                                adapter_sha256=config['adapter_sha256'])
    a, b = metas['three'], metas['six']
    config_diffs = [k for k in set(a['config']) | set(b['config']) if a['config'].get(k) != b['config'].get(k)]
    require(set(config_diffs) == {'adapter', 'adapter_sha256'}, 'Unexpected policy config differences')
    for field in ('ids_sha256', 'selected_ids', 'execution_source_sha256', 'precision', 'health', 'torch_version'):
        require(a[field] == b[field], 'Historical/current evaluation parity mismatch: ' + field)
    matched = [load_json(r) for r in files['matched-68/rollout.jsonl'].splitlines() if r.strip()]
    require(len(matched) == 68 and [r['task_id'] for r in matched] == ids[:68], 'Wrong partial replay coverage')
    matched_meta = load_json(files['matched-68/rollout.meta.json'])
    for field in ('ids_sha256', 'selected_ids', 'execution_source_sha256', 'precision', 'health', 'torch_version', 'config'):
        require(matched_meta[field] == a[field], 'Partial replay metadata mismatch')
    for old, new in zip(groups['three'], matched):
        require(new['run_id'] == matched_meta['run_id'], 'Partial replay run mismatch')
        require({k: v for k, v in old.items() if k not in ('run_id', 'seconds')} ==
                {k: v for k, v in new.items() if k not in ('run_id', 'seconds')}, 'Partial replay differs')
    for i in range(160):
        require(len({groups[n][i]['instruction'] for n in groups}) == 1, 'Task instruction differs')
    policies = {name: summary(rows) for name, rows in groups.items()}
    counted = load_json(files['six/generated-token-audit.json'])
    total = token_total(counted, files['six/rollout.jsonl'], groups['six'])
    policies['six'].update(generated_tokens=total, known_token_subtotal=total,
                           token_count_covered_turns=policies['six']['total_turns'],
                           token_evidence='runner-recorded generated tensor lengths, including stop token; no saved token IDs')
    paired = {f'six_minus_{name}': {
        'score': interval([reward(s) - reward(r) for r, s in zip(groups[name], groups['six'])]),
        'full_rate': interval([success(s) - success(r) for r, s in zip(groups[name], groups['six'])])}
        for name in ('three', 'b1')}
    cohort = cohort_table(groups['b1'], groups['three'], groups['six'])
    require(len(cohort) == 32, 'Frozen historical cohort differs')
    cohort_ids = {r['task_id'] for r in cohort}
    published = load_json(files['comparison.json'])
    for name in groups:
        m = policies[name]
        c = published['groups'][name]
        require(m['full_reward_successes'] == c['full'] and m['generated_action_turns'] == c['actions']
                and np.isclose(m['mean_environment_return'], c['mean_score'], rtol=0, atol=1e-12),
                'Published endpoint mismatch')
    for comparison, metrics in paired.items():
        for metric, value in metrics.items():
            for key in ('diff', 'ci95'):
                require(np.allclose(value[key], published['paired'][comparison][metric][key],
                                    rtol=0, atol=1e-12), 'Published interval mismatch')
    table = list(csv.DictReader(io.StringIO(files['per-task.csv'].decode())))
    require([int(r['task_id']) for r in table] == ids, 'Paired table order mismatch')
    for i, line in enumerate(table):
        require(int(line['in_cohort32']) == int(ids[i] in cohort_ids), 'Cohort table membership mismatch')
        for name, rows in groups.items():
            r = rows[i]
            early = r['done'] and len(r['steps']) <= 3 and 0 < reward(r) < 1 - 1e-6
            require(float(line[name + '_score']) == reward(r) and
                    int(line[name + '_full']) == success(r) and
                    int(line[name + '_turns']) == len(r['steps']) and
                    int(line[name + '_early_partial']) == int(early), 'Paired table outcome mismatch')
    device = load_json(files['six/device.json'])
    require(device['runner_sha256'] == sha(files['execution/evaluate-policy.py']), 'Runner SHA mismatch')
    require(device['torch'] == b['torch_version'] and device['gpu'] == 'NVIDIA GeForce RTX 5060 Ti',
            'Device/runtime record mismatch')
    report = dict(archive_sha256=ARCHIVE_SHA, verified_payloads=len(checks),
                  val_ids_sha256=VAL_SHA, identities=identities, policies=policies, paired=paired,
                  baseline_reuse=dict(historical_raw_byte_identity=True, fresh_matching_tasks=68,
                                     fresh_full160=False, remaining_tasks_replayed=False,
                                     six_config_differences=sorted(config_diffs)),
                  cohort32=dict(count=32, three_full=sum(r['three_full'] for r in cohort),
                                six_full=sum(r['six_full'] for r in cohort),
                                three_early_partial=sum(r['three_early_purchase'] and 0 < r['three_return'] < 1 - 1e-6 for r in cohort),
                                six_early_partial=sum(r['six_early_purchase'] and 0 < r['six_return'] < 1 - 1e-6 for r in cohort)),
                  six_over_six_turns=[dict(task_id=r['task_id'], turns=len(r['steps']),
                                           environment_return=reward(r), done=r['done'])
                                     for r in groups['six'] if len(r['steps']) > 6],
                  cases={str(t): {n: dict(environment_return=reward(next(r for r in rows if r['task_id'] == t)),
                                         actions=[s['action'] for s in next(r for r in rows if r['task_id'] == t)['steps']])
                                 for n, rows in groups.items()} for t in (104, 5604, 4360)},
                  six_device=device, bootstrap=dict(unit='paired task', seed=42, resamples=2000,
                                                    rng='numpy.default_rng', percentile='linear'),
                  scope='seed43 historical val160; historical three-step scores reused after 68 exact matches',
                  limitations=['No independent GPU replay or local final-weight deserialization',
                               'Single training seed and historically used val160; no fresh finaltest',
                               'No six-step terminal-reward arm; no reward-by-horizon interaction estimate',
                               'B1 and historical three-step full token totals unknown'], test_authorization=False)
    return report, cohort


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'output', 'cohort-csv'):
        p.add_argument('--' + name, required=True)
    args = p.parse_args()
    require(not Path(args.output).exists() and not Path(args.cohort_csv).exists(), 'Outputs must be new')
    report, cohort = audit_archive(*verified_archive(args.archive, ARCHIVE_SHA))
    with Path(args.output).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    with Path(args.cohort_csv).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cohort[0]), lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(cohort)
    print(json.dumps({k: report[k] for k in ('verified_payloads', 'paired', 'cohort32')}, indent=2))


if __name__ == '__main__':
    main()
