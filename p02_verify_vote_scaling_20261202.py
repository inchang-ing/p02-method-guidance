"""CPU-only acceptance and paired analysis of the completed fixed400 vote run."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

import p02_temperature_sweep as base
from p02_dev_compare import load_extractor, same_answer, score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'p02_results/vote_scaling_1400_t05'
WORK = 'p02_vote_scaling_1400_t05'
COUNTS = (9, 15, 21, 31)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(data):
    return sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def store(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def main():
    receipt = read(OUT / 'archive_receipt.json')
    archive = OUT / receipt['archive']
    payload = archive.read_bytes()
    require(len(payload) == receipt['archive_bytes'] and digest(payload) == receipt['archive_sha256'],
            'Downloaded archive checksum mismatch.')
    dest = OUT / 'evidence'
    with tarfile.open(archive, 'r:gz') as bundle:
        members = bundle.getmembers()
        names = [m.name for m in members]
        require(len(names) == len(set(names)) and all(m.isfile() for m in members),
                'Duplicate or non-regular archive members.')
        manifest = json.load(bundle.extractfile('temperature_archive_manifest.json'))
        require(set(names) == set(manifest['files']) | {'temperature_archive_manifest.json'},
                'Archive member set differs from manifest.')
        for member in members:
            relative = PurePosixPath(member.name)
            require(not relative.is_absolute() and '..' not in relative.parts and '\\' not in member.name,
                    'Unsafe archive path.')
            target = dest.joinpath(*relative.parts)
            require(target.resolve().is_relative_to(dest.resolve()) and not target.is_symlink(),
                    'Extraction escapes evidence directory.')
            content = bundle.extractfile(member).read()
            if member.name in manifest['files']:
                require(manifest['files'][member.name] == dict(bytes=len(content), sha256=digest(content)),
                        f'Payload checksum mismatch: {member.name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                require(target.read_bytes() == content, 'Existing extracted evidence differs.')
            else:
                with target.open('xb') as stream:
                    stream.write(content)

    work = dest / WORK
    protocol = read(work / 'protocol.json')
    result = read(work / 'results.json')
    done = read(work / 'complete.json')
    recipe = read(work / 'recipe.json')
    require(done == dict(success=True, questions=400, n=31, counts=list(COUNTS),
                         temperature=.5, rounds=1, training_performed=False), 'Completion scope differs.')
    require(protocol == result['protocol'] and protocol['questions'] == 400
            and protocol['counts'] == list(COUNTS) and protocol['rounds'] == 1
            and protocol['sampling'] == dict(n=31, temperature=.5, top_p=.95, max_tokens=512)
            and protocol['max_seq_length'] == 1280 and protocol['additional_training_steps'] == 0
            and protocol['independent_holdout'] is False, 'Protocol differs from authorized scope.')
    require(protocol['runner_sha256'] == digest((ROOT / 'p02_vote_scaling_1400.py').read_bytes())
            == digest((dest / 'p02_vote_scaling_1400.py').read_bytes()), 'Worker code differs.')
    frozen = {}
    for code in (work / 'evidence_code').glob('*.py'):
        require(code.read_bytes() == (ROOT / code.name).read_bytes(), f'Frozen helper differs: {code.name}')
        frozen[code.name] = digest(code.read_bytes())
    template = work / 'evidence_code/P02_Enhancing_Reasoning_Capability_in_LLMs_student.ipynb'
    require(digest(template.read_bytes()) == protocol['template_sha256'], 'Course template differs.')
    prompt = ROOT / 'p02_results/fulltrain_3232_final/evidence/p02_fulltrain_code_3232_v3/p02_five_rules_system_prompt.txt'
    require(digest(prompt.read_bytes()) == protocol['prompt_sha256'] == recipe['prompt_sha256'],
            'Prompt identity differs.')
    require(protocol['source_sha256'] == base.SOURCE_SHA and protocol['native_sha256'] == base.NATIVE_SHA
            and protocol['native_config_sha256'] == '123b2bda8652b87d29211acbaab0d6a79e04f23ff3c6290888c9b46ad4d4ee6c',
            'Wrong old SFT500 + GRPO1400 adapter identities.')
    require(recipe['sampling_params'] == protocol['sampling']
            and recipe['experiment_config']['protocol'] == protocol
            and recipe['experiment_config']['training_performed'] is False
            and recipe['model_config']['max_seq_length'] == 1280, 'Runtime recipe differs.')
    cohort = ROOT / 'p02_results/grpo_from_sft500_final/evidence/p02_grpo_from_sft500_code_v1/p02_sft_trend_cohort.json'
    require(digest(cohort.read_bytes()) == protocol['cohort_file_sha256'], 'Original cohort file differs.')
    ids = protocol['original_indices']
    other_cohort = read(ROOT / 'p02_results/prompt_sft_search_v3_new_controls/new_0800/packet_evidence/p02_prompt_sft_search_v3/protocol.json')
    require(ids == read(cohort)['original_test_indices'] == other_cohort['cohort_indices']
            and len(ids) == len(set(ids)) == 400, 'Fixed400 cohort differs.')
    refs = read(ROOT / 'p02_results/fresh_augmented800/endpoint_evidence/p02_old_best_baseline_512/references.json')
    require(digest(json.dumps(refs, sort_keys=True).encode()) == protocol['references_sha256'],
            'Previously accepted complete official references differ.')
    require(read(work / 'references.json') == {str(i): refs[i] for i in ids}, 'Archived gold/questions differ.')
    identity = digest(json.dumps(protocol, sort_keys=True).encode())
    caches = work / 'raw_cache'
    require({p.name for p in caches.iterdir()} == {f'{3407+1000*i}.json' for i in ids},
            'Missing or additional cached attempts.')
    rows = result['results']
    require(len(rows) == 400 and [r['official_test_index'] for r in rows] == ids, 'Rows missing/reordered.')
    extractor = load_extractor(template)
    vectors = {n: [] for n in COUNTS}
    summaries, details = {}, []
    for i, row in zip(ids, rows):
        cached = read(caches / f'{3407+1000*i}.json')
        require(cached == dict(identity=identity, result=row), 'Raw cache/result mismatch.')
        require(row['question'] == refs[i]['question'] and row['expected'] == refs[i]['expected']
                and row['request_seed'] == 3407+1000*i and 'error_message' not in row,
                'Question/gold/seed/error differs.')
        raw = row['response']
        meta = row['generation_metadata']
        require(len(raw) == len(meta) == 31 and all(isinstance(s, str) for s in raw)
                and all(type(m['tokens']) is int and 0 <= m['tokens'] <= 512 for m in meta),
                'Invalid raw response count or generation metadata.')
        parsed = [extractor(s) for s in raw]
        for n in COUNTS:
            predicted, values = score(parsed[:n], row['expected'])
            vectors[n].append([float(x) for x in values])
            details.append(dict(official_test_index=i, votes=n, predicted=predicted,
                                expected=row['expected'], correct=values[0],
                                completion_accuracy=values[1], has_format=values[2]))
            if n == 31:
                require((predicted, values[0], values[2]) ==
                        (row['predicted'], row['correct'], row['has_format']), 'Stored full31 vote differs.')
        require(math.isfinite(row['elapsed_seconds']) and row['elapsed_seconds'] >= 0, 'Invalid elapsed time.')
    for n in COUNTS:
        values = np.asarray(vectors[n], dtype=float)
        correct = int(values[:, 0].sum())
        # Match the frozen school's explicit sequential accumulation. Newer
        # Python sum(float_values) may compensate rounding, changing the last bit.
        rc = 0.0
        for item in vectors[n]:
            rc += item[1]
        rc /= 400
        rs, rf = correct / 400, float(values[:, 2].sum()) / 400
        summary = dict(eval_size=400, correct=correct, num_errors=0, responses=400*n,
                       solve_rate=rs, completion_accuracy=rc, format_rate=rf,
                       all_wrong=int((values[:, 1] == 0).sum()),
                       performance_component=base.performance(rs, rc, rf))
        require(summary == result['summaries'][str(n)], f'Independent prefix {n} metrics differ.')
        metadata = [m for row in rows for m in row['generation_metadata'][:n]]
        text_pairs = [(extractor(text), row['expected']) for row in rows for text in row['response'][:n]]
        correct_completions = sum(same_answer(pair[0], gold) for pair, gold in text_pairs)
        require(math.isclose(correct_completions/(400*n), rc, abs_tol=1e-12), 'Completion denominator differs.')
        summary.update(correct_completions=correct_completions,
                       formatted_questions=int(values[:, 2].sum()),
                       invalid_format_responses=sum(not pair[1] for pair, _ in text_pairs),
                       output_tokens=sum(m['tokens'] for m in metadata),
                       mean_output_tokens=float(np.mean([m['tokens'] for m in metadata])),
                       length_stop_count=sum(m['finish_reason'] == 'length' for m in metadata),
                       at_512_tokens_count=sum(m['tokens'] == 512 for m in metadata))
        summaries[str(n)] = summary
    paired = {}
    for left, right in ((9, 15), (9, 21), (9, 31), (15, 31)):
        a, b = (np.asarray(vectors[n], dtype=float)[None, :, :] for n in (left, right))
        comparison = base.bootstrap_comparison(a, b, samples=10000, seed=3407)
        comparison.update(wins=int(((a[0, :, 0] == 0) & (b[0, :, 0] == 1)).sum()),
                          losses=int(((a[0, :, 0] == 1) & (b[0, :, 0] == 0)).sum()),
                          nominal_answer_budget_ratio=right/left)
        paired[f'{left}_to_{right}'] = comparison
    memory = read(work / 'eval_memory.json')
    require(memory['visible_total_mib'] == 16384 and memory['sampled_peak_used_mib'] < 16384,
            'Memory evidence does not meet 16GB limit.')
    lengths = read(work / 'input_lengths.json')
    require(set(lengths) == set(map(str, ids)) and max(lengths.values()) + 512 <= 1280,
            'Input lengths differ or exceed context.')
    seconds = sum(r['elapsed_seconds'] for r in rows)
    require(seconds == result['measured_request_seconds'] and result['new_generations'] == 12400,
            'Generation/time accounting differs.')
    verification = dict(verified_utc=datetime.now(timezone.utc).isoformat(), success=True,
                        archive_bytes=len(payload), archive_sha256=digest(payload),
                        archive_regular_members=len(members), manifest_payloads_verified=len(manifest['files']),
                        raw_questions_verified=400, raw_completions_verified=12400,
                        prefix_metrics_independently_replayed=True, frozen_helpers=frozen,
                        protocol=protocol, summaries=summaries, paired_comparisons=paired,
                        memory=memory, max_input_tokens=max(lengths.values()),
                        total_measured_request_seconds=seconds,
                        per_prefix_wall_time_measured=False,
                        archive_manifest_legacy_scope=manifest['scope'],
                        actual_scope=receipt['actual_scope'],
                        bootstrap_scope='Paired question resampling, one reused development cohort, not independent holdout; post-selection intervals unadjusted.')
    store(OUT / 'verification.json', verification)
    with (OUT / 'vote_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['votes', *summaries['9'].keys()])
        writer.writeheader()
        writer.writerows(dict(votes=n, **summaries[str(n)]) for n in COUNTS)
    with (OUT / 'question_prefix_replay.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    lines = ['# SFT500 + GRPO1400: fixed400 vote count comparison', '',
             'Completed one round at temperature0.5, top_p0.95, output512/context1280. '
             'Each question generated31 unmodified answers once; each condition uses its first9/15/21/31. '
             'No training or additional generation was performed during this CPU analysis.', '',
             '| Votes | Correct | Rs | Rc | Question Rf | All wrong | Course P (excludes B) |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for n in COUNTS:
        s = summaries[str(n)]
        lines.append(f"| {n} | {s['correct']}/400 | {100*s['solve_rate']:.2f}% | "
                     f"{100*s['completion_accuracy']:.2f}% | {100*s['format_rate']:.2f}% | "
                     f"{s['all_wrong']} | {s['performance_component']:.3f} |")
    lines += ['', '31 votes has the highest observed Rs and P in this run. '
              'Most of the observed voting gain is already present at15 votes. '
              '31 versus15 adds only2 net solved questions for31/15 times the nominal answer budget. '
              'More votes do not guarantee a higher vote accuracy on each question. '
              'Question Rf requires every answer in the prefix to have valid format, so it can decrease as n grows. '
              'Prefix Rc changes do not demonstrate a change in model capability.', '',
              f'The whole31-answer requests took {seconds/60:.2f} minutes, summed across400 questions. '
              'Per-prefix wall times were not measured. '
              f"Sampled peak GPU use: {memory['sampled_peak_used_mib']:.1f}/16384MiB. "
              f"Largest complete input: {max(lengths.values())} tokens; no input truncation required.", '',
              '| Comparison | Paired wins/losses | Delta Rs | Paired95% bootstrap interval |',
              '|---|---:|---:|---:|']
    for label, c in paired.items():
        lo, hi = c['solve_rate']['ci95']
        lines.append(f"| {label} | {c['wins']}/{c['losses']} | "
                     f"{100*c['solve_rate']['delta']:+.2f}pp | [{100*lo:+.2f}, {100*hi:+.2f}]pp |")
    lines += ['', 'These400 questions originate in the official test set and have already been used for '
              'development/model selection. Results and question-paired intervals are descriptive, '
              'not an independent final test or a guarantee of generalization. '
              'Intervals use10000 question-level resamples and are not adjusted for post-selection. '
              'The historical9-answer run is not used as the matched baseline.', '',
              'Archive note: the unchanged shared archive utility retains the legacy manifest scope '
              '"Fixed400 temperature development comparison". The pinned protocol and receipt identify '
              'the actual experiment as vote-count comparison at temperature0.5.', '',
              'All451 archive members,450 payload digests,400 raw caches and all12400 raw answers '
              'were checked locally. All four prefix summaries match the school results. '
              'No final submission or full1319/four-round evaluation is claimed.', '']
    (OUT / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
    record = read(OUT / 'execution_record.json')
    live = read(OUT / 'live_probe.json')
    record.update(complete=True, local_raw_replay_verified=True, actual_completed_questions=400,
                  actual_live_pid=None, actual_process_state=None, gpu_used_total_mib='0, 16384',
                  last_observed_utc=live.get('utc', live.get('observed_utc')),
                  archive_sha256=digest(payload), verification_path='verification.json',
                  final_summaries=summaries)
    store(OUT / 'execution_record.json', record)
    print(json.dumps(dict(success=True, summaries=summaries, paired=paired,
                          measured_request_minutes=seconds/60, memory=memory), indent=2))


if __name__ == '__main__':
    main()
