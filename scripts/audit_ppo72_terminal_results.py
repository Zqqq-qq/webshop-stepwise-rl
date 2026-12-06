"""Independent saved-val160 arithmetic for the seed43 six-step reward contrast."""
import argparse
import csv
import json
from pathlib import Path

from audit_prm_hidden_results import verified_archive, load_json, sha
from audit_ppo70_final_validation import require, validate_rows
from audit_ppo70_six_step_results import interval, token_total
from evaluate_ppo_six_vs_three import VAL_SHA, reward, success, summary

ARCHIVE_SHA = '630d591b1ccd4e7bf54bb2c8ebf6c4a89b4baed16400e7abdd9c026fdda66276'
REFERENCE_SHA = {
    'b1': '587e506482a237407816378171c8a74bc2247b12f853faabd2465a14ed7226bd',
    'arm4_six': '6219a6c227fd388647525d78bee2b995bc968379db09578b34361984a5a09434',
    'terminal_three': 'bff4dc0282cdaa08a4aec93d1b7d3c6447a0d3e3b99a3d97f9c4c44b65e3950f'}
CONTRASTS = [('arm4_six', 'terminal_six'), ('arm4_six', 'b1'),
             ('terminal_six', 'b1'), ('terminal_six', 'terminal_three')]


def audit(files, checks):
    import numpy as np
    require(sha(files['evaluation/val_ids.json']) == VAL_SHA, 'Frozen ID SHA mismatch')
    ids = load_json(files['evaluation/val_ids.json'])
    groups, identities, metas = {}, {}, {}
    common = None
    fields = ('model', 'revision', 'base_weights_sha256', 'goal_fingerprint',
              'context_length', 'max_steps', 'max_new_tokens', 'load_in_4bit', 'seed',
              'policy_dtype', 'temperature', 'top_p', 'top_k', 'beta', 'repeats')
    for name in ('b1', 'terminal_three', 'arm4_six', 'terminal_six'):
        prefix = 'evaluation/' + name + '/'
        raw = files[prefix + 'rollout.jsonl']
        rows = [load_json(line) for line in raw.splitlines() if line.strip()]
        validate_rows(rows, ids)
        meta = load_json(files[prefix + 'rollout.meta.json'])
        config = load_json(files[prefix + 'config.json'])
        require(sha(files[prefix + 'config.json']) == meta['config_sha256'] and
                config == meta['config'], name + ': effective config mismatch')
        require(meta['ids_sha256'] == VAL_SHA and meta['selected_ids'] == ids,
                name + ': metadata task order mismatch')
        require(all(r['run_id'] == meta['run_id'] and r['goal_fingerprint'] == config['goal_fingerprint']
                    for r in rows), name + ': raw identity mismatch')
        require(meta['precision']['selected_load_dtype'] == 'torch.float32' and
                set(meta['precision']['parameter_numel_by_dtype']) == {'torch.float32'}, 'Precision mismatch')
        parity = {key: config[key] for key in fields}
        if common is None:
            common = parity
        require(parity == common, 'Evaluation settings differ')
        require((config['max_steps'], config['max_new_tokens'], config['context_length'],
                 config['temperature'], config['load_in_4bit']) == (10, 128, 2048, 0, False),
                'Unexpected evaluation protocol')
        for filename, digest in meta['execution_source_sha256'].items():
            require(sha(files['evaluation-inputs/evaluation-source/src/webshop_lab/' + filename]) == digest,
                    'Execution source mismatch')
        if name in REFERENCE_SHA:
            require(sha(raw) == REFERENCE_SHA[name], 'Historical reference byte identity differs')
        groups[name], metas[name] = rows, meta
        identities[name] = dict(run_id=meta['run_id'], jsonl_sha256=sha(raw),
                                meta_sha256=sha(files[prefix + 'rollout.meta.json']),
                                config_sha256=meta['config_sha256'], adapter_sha256=config['adapter_sha256'])
    for meta in metas.values():
        require(meta['health'] == metas['terminal_six']['health'] and
                meta['torch_version'] == metas['terminal_six']['torch_version'], 'Environment/runtime differs')
    for i in range(160):
        require(len({rows[i]['instruction'] for rows in groups.values()}) == 1,
                'Paired task instructions differ')
    policies = {name: dict(**summary(rows), purchases=sum(r['done'] for r in rows),
                          max_steps_tasks=sum(r['termination'] == 'max_steps' for r in rows))
                for name, rows in groups.items()}
    counts = load_json(files['evaluation/terminal_six/generated-token-audit.json'])
    policies['terminal_six'].update(generated_tokens=token_total(
        counts, files['evaluation/terminal_six/rollout.jsonl'], groups['terminal_six']),
        token_evidence='Saved generated tensor lengths including stop token, not original token IDs')
    # Summary's token-ID coverage is deliberately left separate from the external counter.
    paired = {}
    for left, right in CONTRASTS:
        paired[left + '_minus_' + right] = {
            'environment_score': interval([reward(a) - reward(b) for a, b in zip(groups[left], groups[right])]),
            'full_success_rate': interval([success(a) - success(b) for a, b in zip(groups[left], groups[right])])}
    claimed = load_json(files['comparison.json'])
    for name, result in policies.items():
        original = claimed['scores'][name]
        require(result['tasks'] == original['tasks'] and
                result['full_reward_successes'] == original['full_successes'] and
                result['purchases'] == original['purchases'] and
                np.isclose(result['mean_environment_return'], original['mean_environment_score'],
                           rtol=0, atol=1e-12), 'Published endpoint mismatch')
    for name, comparison in paired.items():
        for metric, value in comparison.items():
            original = claimed['paired_differences'][name][metric]
            require(np.isclose(value['diff'], original['mean'], rtol=0, atol=1e-12) and
                    np.allclose(value['ci95'], original['ci95'], rtol=0, atol=1e-12),
                    'Published paired interval mismatch')
    terminal, arm = groups['terminal_six'], groups['arm4_six']
    gains = [a['task_id'] for a, b in zip(arm, terminal) if success(a) and not success(b)]
    losses = [a['task_id'] for a, b in zip(arm, terminal) if not success(a) and success(b)]
    device = load_json(files['evaluation/terminal_six/device.json'])
    require(device['runner_sha256'] == sha(files['evaluation-inputs/evaluate-policy.py']), 'Runner identity mismatch')
    require(device['torch'] == metas['terminal_six']['torch_version'], 'Device/runtime mismatch')
    require(sha(files['checkpoint/adapter/adapter_model.safetensors']) ==
            identities['terminal_six']['adapter_sha256'], 'Final adapter file identity mismatch')
    records = [dict(task_id=ids[i], **{name + '_' + field: value for name, rows in groups.items()
               for field, value in [('return', reward(rows[i])), ('full', success(rows[i])),
                                    ('purchase', rows[i]['done']), ('turns', len(rows[i]['steps'])),
                                    ('termination', rows[i]['termination'])]}) for i in range(160)]
    result = dict(archive_sha256=ARCHIVE_SHA, verified_payloads=len(checks), val_ids_sha256=VAL_SHA,
                  identities=identities, common_evaluation_config=common, policies=policies,
                  paired_differences=paired,
                  six_step_success_pairing=dict(both_full=sum(success(a) and success(b) for a, b in zip(arm, terminal)),
                                               arm4_only=gains, terminal_only=losses,
                                               neither_full=sum(not success(a) and not success(b) for a, b in zip(arm, terminal))),
                  terminal_six_device=device, bootstrap=dict(unit='paired task', repeats=2000,
                                                             rng='numpy.default_rng(42)', percentile='linear'),
                  scope='Independent saved-output val160 statistics; single training seed43',
                  limitations=['No independent GPU inference, tensor deserialization or training-chain acceptance',
                               'Historical reference rows reused byte-for-byte from prior audits',
                               'Final training config/critic/optimizer/reload review belongs to Jun',
                               'Intervals include zero; no superiority, equivalence or fresh-test claim'],
                  test_authorization=False)
    return result, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'output', 'paired-csv'):
        p.add_argument('--' + name, required=True)
    args = p.parse_args()
    require(not Path(args.output).exists() and not Path(args.paired_csv).exists(), 'Outputs must be new')
    result, records = audit(*verified_archive(args.archive, ARCHIVE_SHA))
    with Path(args.output).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    with Path(args.paired_csv).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({k: result[k] for k in ('verified_payloads', 'policies', 'paired_differences',
                                           'six_step_success_pairing')}, indent=2))


if __name__ == '__main__':
    main()
