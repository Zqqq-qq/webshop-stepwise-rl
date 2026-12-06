"""Independent saved-output replay of PR68's encoding/data diagnostic controls."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess

from audit_prm_hidden_results import verified_archive, load_json, sha
from audit_ppo70_final_validation import require

ARCHIVE_SHA = '79c333709663a2b252c7124181ae2b163829a68be4553c66a18c4350cc45a5d0'
REFERENCE_SHA = 'ae7ebc7e9a6382599dfcb5da7254cf2099cfbc3ae433afa24c52625ecd0c43d9'
SUMMARY_COMMIT = '8b7c6acd12fa13c5ade9f4d5937696ec282e246a'
TRAIN_COMMIT = 'c87921cd26e6aadce19010918cfde77cea314e37'
GROUPS = ('common480-legacy', 'common480-causal', 'full693-causal')


def interval(values):
    import numpy as np
    array = np.array(values, dtype=float)
    index = np.random.default_rng(42).integers(0, len(array), (10000, len(array)))
    return dict(mean=float(array.mean()), ci95=np.percentile(array[index].mean(axis=1), [2.5, 97.5]).tolist())


def equal_numbers(actual, expected):
    if isinstance(actual, dict):
        require(set(actual) == set(expected), 'Summary keys differ')
        for key in actual:
            equal_numbers(actual[key], expected[key])
    elif isinstance(actual, list):
        require(len(actual) == len(expected), 'Summary list lengths differ')
        for a, b in zip(actual, expected):
            equal_numbers(a, b)
    elif isinstance(actual, (int, float)) and type(actual) is not bool:
        require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), 'Recomputed value differs')
    else:
        require(actual == expected, 'Summary value differs')


def audit(files, checks, reference, source):
    rows = lambda name: [load_json(line) for line in files[name].splitlines() if line.strip()]
    locked = load_json(files['original-run/evaluation-inputs.json'])
    pairs = rows('locked-dev64/primary-pairs.jsonl')
    natural = rows('locked-dev64/primary-b1.jsonl')
    ids = [r['task_id'] for r in natural]
    require(len(ids) == len(set(ids)) == 64 and [r['task_id'] for r in pairs] == ids, 'Task coverage differs')
    require(sha(files['locked-dev64/primary-pairs.jsonl']) == locked['pairs_sha256'], 'Frozen pair SHA mismatch')
    for name in ('primary-pairs.jsonl', 'primary-b1.jsonl', 'old-target-scores.json',
                 'old-alternative-scores.json', 'old-natural-scores.json'):
        require(files['locked-dev64/' + name] == reference[name], 'Prior reference bytes changed: ' + name)
    require(files['recomputed/summarize_prm_controlled.py'] == source, 'Archived summarizer differs from reviewed patch')
    provenance = load_json(files['provenance.json'])
    require(provenance['training_source'] == TRAIN_COMMIT and provenance['summary_source'] == SUMMARY_COMMIT,
            'Source provenance differs')
    pred = {}
    for group in ('old-reference',) + GROUPS:
        for side in ('target', 'alternative', 'natural'):
            path = ('locked-dev64/old-' + side + '-scores.json' if group == 'old-reference'
                    else 'original-run/' + group + '-' + side + '-scores.json')
            data = load_json(files[path])
            raw = files['locked-dev64/' + ('primary-b1.jsonl' if side == 'natural' else side + '.samples.jsonl')]
            require(sha(raw) == locked['inputs'][side]['sha256'] == data['input_sha256'], 'Scoring input SHA differs')
            require(not data['rejected'] and data['total_samples'] == 64 and
                    data['device'] == 'cuda' and data['policy_context_length'] == 2048 and
                    data['policy_max_new_tokens'] == 128, 'Scoring metadata differs')
            predictions = data['predictions']
            require([r['task_id'] for r in predictions] == ids, 'Prediction task order differs')
            if group != 'old-reference':
                contract = files['original-run/' + group + '/step-174-scoring-contract.json']
                require(data['scoring_contract_sha256'] == sha(contract), 'Scored checkpoint contract differs')
            for i, prediction in enumerate(predictions):
                require(all(math.isfinite(v) for v in prediction['step_scores'] + [prediction['total']]),
                        'Non-finite prediction')
                require(math.isclose(math.fsum(prediction['step_scores']), prediction['total'], abs_tol=1e-7),
                        'Step sum differs')
                require(len(prediction['prefix_traces']) == len(prediction['step_scores']), 'Prefix coverage differs')
                if group != 'old-reference':
                    original = pred['old-reference', side][i]
                    for key in ('input_ids_sha256', 'score_token_index', 'skip_reason', 'asin_length_fallback'):
                        require([t[key] for t in prediction['prefix_traces']] == [t[key] for t in original['prefix_traces']],
                                'Cross-scorer encoded view differs')
            pred[group, side] = predictions
    details, metrics = {}, {}
    for group in ('old-reference',) + GROUPS:
        records = []
        for i, pair in enumerate(pairs):
            truth = [pair[side]['final_reward'] if pair[side]['done'] else 0. for side in ('target', 'alternative')]
            delta = truth[0] - truth[1]
            require(math.isclose(delta, pair['environment_delta'], abs_tol=1e-12), 'Frozen label/outcome mismatch')
            target, alternative = pred[group, 'target'][i], pred[group, 'alternative'][i]
            gap = target['step_scores'][pair['branch']] - alternative['step_scores'][pair['branch']]
            records.append(dict(task_id=ids[i],
                                paired_mse=((target['total'] - truth[0]) ** 2 + (alternative['total'] - truth[1]) ** 2) / 2,
                                natural_mse=(pred[group, 'natural'][i]['total'] -
                                             (natural[i]['final_reward'] if natural[i]['done'] else 0.)) ** 2,
                                correct=int(gap * (1 if delta > 0 else -1) > 1e-5) if delta else None,
                                margin=gap * (1 if delta > 0 else -1) if delta else None,
                                abs_branch_gap=abs(gap)))
        contrasted = [r for r in records if r['correct'] is not None]
        require(len(contrasted) == 36, 'Contrast denominator differs')
        details[group] = records
        metrics[group] = dict(directional_correct=sum(r['correct'] for r in contrasted), directional_pairs=36,
                             mean_signed_click_margin=statistics.mean(r['margin'] for r in contrasted),
                             median_abs_click_gap_contrast36=statistics.median(r['abs_branch_gap'] for r in contrasted),
                             paired_mse_all64=statistics.mean(r['paired_mse'] for r in records),
                             natural_mse64=statistics.mean(r['natural_mse'] for r in records))
    comparisons = {}
    for before, after in ((GROUPS[0], GROUPS[1]), (GROUPS[1], GROUPS[2]), ('old-reference', GROUPS[2])):
        comparisons[after + '_minus_' + before] = {
            key: interval([b[key] - a[key] for a, b in zip(details[before], details[after]) if a[key] is not None])
            for key in ('correct', 'margin', 'paired_mse', 'natural_mse')}
    expected = load_json(files['recomputed/comparison.json'])
    original = load_json(files['original-run/comparison.json'])
    require(expected['pairs_sha256'] == locked['pairs_sha256'], 'Summary missing frozen label SHA')
    for key, value in (('metrics', metrics), ('per_task', details), ('paired_comparisons', comparisons)):
        equal_numbers(value, expected[key])
        equal_numbers(value, original[key])
    training, schedules, initial = {}, {}, set()
    for group in GROUPS:
        prefix = 'original-run/' + group + '/'
        run = load_json(files[prefix + 'run.json'])
        require(run['source_commit'] == TRAIN_COMMIT, 'Training execution source differs')
        initial.add(run['initial_trainable_sha256'])
        updates = rows(prefix + 'updates.jsonl')
        require([r['step'] for r in updates] == list(range(1, 175)), 'Training update gap')
        flat = [task for row in updates for task in row['task_ids']]
        pool = 693 if group == 'full693-causal' else 480
        require(len(flat) == 1392 and len(set(flat)) == pool and all(len(r['task_ids']) == 8 for r in updates),
                'Training coverage/budget differs')
        require(flat == [flat[i % pool] for i in range(len(flat))], 'Ordered repeated schedule differs')
        schedules[group] = flat
        reload = load_json(files['original-run/' + group + '-reload.json'])
        require(reload['reference_match'] and reload['max_abs_error'] == 0 and
                reload['reference_sha256'] == sha(files[prefix + 'checkpoint-reference.json']), 'Saved reload record differs')
        for step in (87, 174):
            checkpoint = prefix + 'step-' + str(step) + '/'
            for line in files[checkpoint + 'SHA256SUMS'].decode().splitlines():
                digest, filename = line.split(None, 1)
                require(sha(files[checkpoint + filename.strip().lstrip('*')]) == digest, 'Inner checkpoint SHA differs')
            contract = load_json(files[prefix + 'step-' + str(step) + '-scoring-contract.json'])
            require(contract['checkpoint_manifest_sha256'] == sha(files[checkpoint + 'prm-manifest.json']),
                    'Contract manifest mismatch')
            for filename, digest in contract['payload_sha256'].items():
                require(sha(files[checkpoint + filename]) == digest, 'Contract payload mismatch')
        training[group] = dict(updates=174, presentations=1392, unique_tasks=pool,
                               initial_trainable_sha256=run['initial_trainable_sha256'],
                               saved_reload_max_error=reload['max_abs_error'])
    require(len(initial) == 1 and schedules[GROUPS[0]] == schedules[GROUPS[1]], 'Common initialization/task order differs')
    return dict(scope='Independent saved-output diagnostics on previously revealed dev64',
                archive_sha256=ARCHIVE_SHA, verified_payloads=len(checks),
                reviewed_summary_commit=SUMMARY_COMMIT, summary_sha256=sha(source), training_commit=TRAIN_COMMIT,
                pairs_sha256=locked['pairs_sha256'], tasks=64, contrasts=36, ties=28,
                metrics=metrics, paired_comparisons=comparisons, per_task=details, training_records=training,
                all_original_and_recomputed_statistics_match=True,
                limitations=['No GPU inference/retraining, tokenizer re-encoding or tensor/optimizer deserialization',
                             'Checkpoint payload hashes and saved reload records checked; no fresh reload execution',
                             'Already revealed dev64, one training seed; not new generalization evidence',
                             'Equal updates/presentations; 480/693 pools have different effective passes'],
                test_authorization=False, automatic_promotion=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'reference-archive', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    require(not Path(args.output).exists(), 'Output must be new')
    files, checks = verified_archive(args.archive, ARCHIVE_SHA, 'SHA256SUMS')
    reference, _ = verified_archive(args.reference_archive, REFERENCE_SHA)
    source = subprocess.check_output(['git', 'show', SUMMARY_COMMIT + ':scripts/summarize_prm_controlled.py'])
    result = audit(files, checks, reference, source)
    with Path(args.output).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps({k: result[k] for k in ('verified_payloads', 'metrics', 'paired_comparisons')}, indent=2))


if __name__ == '__main__':
    main()
