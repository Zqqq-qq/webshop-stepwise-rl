"""Independent replay of PR70's five archived val160 groups; no model execution."""
import argparse
import csv
import io
import json
import math
from pathlib import Path

from audit_prm_hidden_results import load_json, sha, verified_archive
from evaluate_ppo_six_vs_three import VAL_SHA, reward, success, summary

ARCHIVE_SHA = '1ab42de5a9410c23e87984318e1d1eb561dd9d5cc18ccd526d3d7ad0d2d1597e'
NAMES = ('b1', 'terminal-seed42', 'neural_potential-seed42',
         'terminal-seed43', 'neural_potential-seed43')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_rows(rows, ids):
    require(len(ids) == 160 and len(set(ids)) == 160, 'Invalid frozen task list')
    require([r['task_id'] for r in rows] == ids, 'Missing/duplicate/reordered tasks')
    for r in rows:
        value = r['final_reward']
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                'Invalid final reward')
        require(type(r['done']) is bool and r['termination'] in
                ('purchase', 'max_steps', 'context_limit'), 'Invalid outcome')
        require(r['done'] == (r['termination'] == 'purchase'), 'Purchase/done mismatch')
        require(r['repeat'] == 0 and len(r['steps']) <= 10, 'Wrong evaluation budget')
        if r['termination'] == 'context_limit':
            require(value == 0 and bool(r.get('context_error')), 'Malformed context failure')
        else:
            require(bool(r['steps']), 'Empty technical failure')
        require(r['success'] == bool(success(r)), 'Recorded success disagrees with outcome')


def clustered_difference(groups, metric):
    import numpy as np

    # Keep the same task together across both seeds. Seeds are not resampled;
    # this interval is conditional on the two observed training runs.
    differences = np.array([
        [metric(b) - metric(a) for a, b in zip(groups[f'terminal-seed{seed}'],
                                             groups[f'neural_potential-seed{seed}'])]
        for seed in (42, 43)], dtype=float)
    per_task = differences.mean(axis=0)
    indices = np.random.default_rng(42).integers(0, 160, size=(2000, 160))
    return dict(mean_difference=float(per_task.mean()),
                ci95=np.percentile(per_task[indices].mean(axis=1), [2.5, 97.5]).tolist(),
                per_seed_differences=differences.mean(axis=1).tolist())


def audit(files, checks):
    import numpy as np

    ids_path = 'source-evaluation/results/env-2026-11-17/val_ids.json'
    require(sha(files[ids_path]) == VAL_SHA, 'Frozen val byte hash mismatch')
    ids = load_json(files[ids_path])
    protocol = load_json(files['validation/protocol.json'])
    require(protocol['evaluation']['ids_sha256'] == VAL_SHA, 'Protocol task SHA mismatch')
    groups, identities = {}, {}
    common_config = None
    parity_fields = ('model', 'revision', 'base_weights_sha256', 'goal_fingerprint',
                     'context_length', 'max_steps', 'max_new_tokens', 'load_in_4bit',
                     'seed', 'policy_dtype', 'temperature', 'top_p', 'top_k', 'beta', 'repeats')
    for name in NAMES:
        prefix = 'validation/' + name
        raw = files[prefix + '.val.jsonl']
        rows = [load_json(line) for line in raw.splitlines() if line.strip()]
        validate_rows(rows, ids)
        meta = load_json(files[prefix + '.val.meta.json'])
        config_raw = files[prefix + '.eval.config.json']
        config = load_json(config_raw)
        require(sha(config_raw) == meta['config_sha256'] and config == meta['config'],
                name + ': config identity mismatch')
        require(meta['selected_ids'] == ids and meta['ids_sha256'] == VAL_SHA,
                name + ': metadata frozen IDs mismatch')
        require(all(r['run_id'] == meta['run_id'] and
                    r['goal_fingerprint'] == config['goal_fingerprint'] for r in rows),
                name + ': rollout identity mismatch')
        require(meta['health']['ready'] and meta['health']['goal_fingerprint'] == config['goal_fingerprint']
                and meta['health']['alignment_mismatches'] == 0, name + ': environment mismatch')
        require(meta['precision']['selected_load_dtype'] == 'torch.float32' and
                set(meta['precision']['parameter_numel_by_dtype']) == {'torch.float32'},
                name + ': precision mismatch')
        for key in ('context_length', 'max_steps', 'max_new_tokens', 'load_in_4bit',
                    'policy_dtype', 'temperature', 'repeats'):
            require(config[key] == protocol['evaluation'][key], name + ': protocol mismatch ' + key)
        parity = {key: config[key] for key in parity_fields}
        if common_config is None:
            common_config = parity
        require(parity == common_config, name + ': evaluation config parity mismatch')
        for filename, digest in meta['execution_source_sha256'].items():
            require(sha(files['source-evaluation/src/webshop_lab/' + filename]) == digest,
                    name + ': execution source mismatch ' + filename)
        if name != 'b1':
            require(sha(files['training/' + name + '/final/adapter/adapter_model.safetensors'])
                    == config['adapter_sha256'], name + ': final policy mismatch')
        groups[name] = rows
        identities[name] = dict(run_id=meta['run_id'], jsonl_sha256=sha(raw),
                                meta_sha256=sha(files[prefix + '.val.meta.json']),
                                config_sha256=sha(config_raw), adapter_sha256=config['adapter_sha256'])
    for index in range(160):
        require(len({groups[n][index]['instruction'] for n in NAMES}) == 1,
                'Task instruction differs across policies')
    policies = {name: summary(rows) for name, rows in groups.items()}
    paired = {label: clustered_difference(groups, metric) for label, metric in
              (('environment_return', reward), ('full_reward_success', success))}
    reported = load_json(files['validation/comparison.json'])
    for name, metrics in policies.items():
        original = reported['metrics'][name]
        require(metrics['full_reward_successes'] == original['full_reward_successes'] and
                math.isclose(metrics['mean_environment_return'], original['mean_terminal_reward'], abs_tol=1e-12)
                and metrics['tasks'] == original['episodes'], name + ': published result mismatch')
    for label, result in paired.items():
        for key in ('mean_difference', 'ci95', 'per_seed_differences'):
            require(np.allclose(result[key], reported['neural_minus_terminal'][label][key],
                                rtol=0, atol=1e-12), 'Published paired interval mismatch')
    table = list(csv.DictReader(io.StringIO(files['validation/per-task.csv'].decode())))
    require([int(r['task_id']) for r in table] == ids, 'Paired table task mismatch')
    for index, line in enumerate(table):
        for name in NAMES:
            r = groups[name][index]
            require(float(line[name + '_environment_return']) == reward(r) and
                    int(line[name + '_full_reward']) == success(r) and
                    int(line[name + '_turns']) == len(r['steps']) and
                    line[name + '_termination'] == r['termination'], 'Paired table outcome mismatch')
    return dict(archive_sha256=ARCHIVE_SHA, verified_payloads=len(checks),
                val_ids_sha256=VAL_SHA, raw_trajectory_count=800, identities=identities,
                common_evaluation_config=common_config, policies=policies,
                neural_minus_terminal=paired, paired_table_cells_checked=160 * 5 * 4,
                bootstrap=dict(unit='task shared across seeds', tasks=160, seeds=[42, 43],
                               resamples=2000, rng='numpy.default_rng(42)',
                               percentile='linear 2.5/97.5', direction='neural minus terminal'),
                scope='Saved three-step training endpoints; historical val160, not fresh finaltest',
                limitations=['Only two training seeds; intervals condition on observed seeds',
                             'Historical val/B1 SFT exposure retained',
                             'Historical actual generated tokens unavailable; remain null',
                             'Optimizer/RNG resume and live GPU execution not signed off here',
                             'No six-step comparison results in this audit'], test_authorization=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    require(not Path(args.output).exists(), 'Output must be new')
    files, checks = verified_archive(args.archive, ARCHIVE_SHA)
    result = audit(files, checks)
    with Path(args.output).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps(dict(verified_payloads=len(checks), policies=result['policies'],
                          neural_minus_terminal=result['neural_minus_terminal']), indent=2))


if __name__ == '__main__':
    main()
