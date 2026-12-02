"""Full GSM8K SFT3000 -> GRPO2000 -> one LoRA evaluation in the course environment.

Run from the course repository with its frozen uv environment. Each stage runs in
a fresh process, uses stock Trainer recovery and preserves the course evaluator.
"""
import argparse
from collections import Counter, deque
from contextlib import chdir
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Thread
import time

HERE = Path(__file__).resolve().parent
MODEL = '/home/jovyan/reasoning-and-agents-shared/huggingface/models/Qwen2-1.5B-Instruct'
STUDENT = 'P02_Enhancing_Reasoning_Capability_in_LLMs_student.ipynb'
DEMO_IDS = (5870, 4724, 4666)
SEED = 3407


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def prompt_for(source_id, prompt):
    blocks = prompt.split('\nQ: ')
    if len(blocks) != 4:
        raise ValueError('Expected exactly three frozen demonstrations.')
    return blocks[0] + ''.join('\nQ: ' + b for i, b in zip(DEMO_IDS, blocks[1:]) if i != source_id)


def context_limits(longest_prompt, longest_full):
    prompt = math.ceil(longest_prompt / 32) * 32
    total = math.ceil(max(1152, longest_full, prompt + 320) / 128) * 128
    return prompt, total


def padded_ids(size):
    return list(range(size)) + list(range((-size) % 4))


def encode_example(tokenizer, messages, response):
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': response}],
                                         tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError('Assistant token boundary does not match the chat template.')
    return {'input_ids': full, 'attention_mask': [1] * len(full),
            'labels': [-100] * len(prefix) + full[len(prefix):]}


def cached_solver_source(source):
    """Add durable raw-response storage to the student-owned solver only."""
    start = '    question = problem["question"]'
    cache = '''    cache_path = Path(eval_cache_dir) / f"{request_seed}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached["identity"] != eval_cache_identity or cached["result"]["question"] != problem["question"]:
            raise ValueError("Cached response belongs to a different frozen evaluation.")
        return cached["result"]
'''
    if source.count('        return {') != 2 or start not in source:
        raise ValueError('Unrecognized student solver layout.')
    source = source.replace(start, cache + start).replace('        return {', '        result = {')
    save = '''        write_json(cache_path, {"identity": eval_cache_identity, "result": result})
        return result
'''
    source = source.replace('    except Exception as error:', save + '    except Exception as error:')
    return source.rstrip() + '\n' + save


def course_namespace(template, model=False, total=1152):
    nb = json.loads(template.read_text(encoding='utf-8-sig'))
    ns = {'__name__': '__course__'}
    cells = [19, 23, 25, 27]
    for i in cells:
        exec(compile(''.join(nb['cells'][i]['source']), f'<course {i}>', 'exec'), ns)
    cfg = ns['recipe_dic']
    cfg['model_config'].update(model=MODEL, lora_rank=32, lora_alpha=32, max_seq_length=total)
    if model:
        exec(compile(''.join(nb['cells'][31]['source']), '<course model>', 'exec'), ns)
        peft = ns['model'].peft_config['default']
        count = sum(p.numel() for p in ns['model'].parameters() if p.requires_grad)
        if (peft.r, peft.lora_alpha, peft.use_rslora, count) != (32, 32, False, 36929536):
            raise ValueError(f'Unexpected adapter: {peft}, count={count}')
    for i in [36, 41, 48, 50, 55, 62, 67]:
        exec(compile(''.join(nb['cells'][i]['source']), f'<course {i}>', 'exec'), ns)
    sys.path.insert(0, str(HERE / 'p02_fulltrain_tools'))
    from p02_recipe_v3 import EQUATIONS
    ns['Fraction'] = __import__('fractions').Fraction
    exec(compile(EQUATIONS, '<v3 arithmetic reward>', 'exec'), ns)
    return ns


def diagnose(args):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from fractions import Fraction
    sys.path.insert(0, str(HERE / 'p02_fulltrain_tools'))
    from p02_recipe_v3 import EQUATIONS
    checks = {'re': re, 'Fraction': Fraction}
    exec(EQUATIONS, checks)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = load_dataset('openai/gsm8k', 'main', split='train')
    if len(rows) != 7473:
        raise ValueError(f'Expected 7473 train rows, got {len(rows)}')
    prompt = args.prompt.read_text(encoding='utf-8-sig').strip()
    overrides = json.loads((HERE / 'p02_reference_overrides.json').read_text(encoding='utf-8'))
    # Verify the three source labels even though the demonstrations paraphrase them.
    if [rows[i]['answer'].split('####')[-1].strip() for i in DEMO_IDS] != ['420', '12', '25']:
        raise ValueError('Demonstration source labels differ from the audited data.')
    prepared, lengths, flags = [], [], []
    for source_id, row in enumerate(rows):
        gold = row['answer'].split('####')[-1].strip()
        Fraction(gold.replace(',', ''))
        rationale = overrides.get(str(source_id), {}).get('rationale', checks['reference_rationale'](row['answer']))
        if not rationale or '####' not in row['answer']:
            raise ValueError(f'Missing supervised target at {source_id}')
        messages = [{'role': 'system', 'content': prompt_for(source_id, prompt)},
                    {'role': 'user', 'content': row['question']}]
        response = f'<think>{rationale}</think>\n<answer>{gold}</answer>'
        encoded = encode_example(tokenizer, messages, response)
        plen = len(encoded['labels']) - sum(x != -100 for x in encoded['labels'])
        lengths.append({'source_id': source_id, 'prompt': plen, 'full': len(encoded['input_ids'])})
        annotations = re.findall(r'<<([^<>]+)>>', row['answer'])
        unverified = [x for x in annotations if checks['checked_equation'](x.replace(',', '')) is None]
        if unverified or not annotations:
            flags.append({'source_id': source_id, 'unverified_equations': unverified,
                          'question': row['question'], 'official_answer': row['answer']})
        prepared.append({'source_id': source_id, 'prompt': messages, 'answer': gold,
                         'response': response, **encoded})
    max_prompt, max_full = max(x['prompt'] for x in lengths), max(x['full'] for x in lengths)
    prompt_limit, total = context_limits(max_prompt, max_full)
    versions = {}
    for name in ['torch', 'trl', 'peft', 'unsloth', 'vllm', 'transformers', 'datasets']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    data_hash = sha256(json.dumps([{'question': x['question'], 'answer': x['answer']} for x in rows],
                                 ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    report = dict(rows=len(rows), dataset_fingerprint=rows._fingerprint, data_sha256=data_hash,
                  prompt_sha256=digest(args.prompt), template_sha256=digest(args.template),
                  max_prompt_tokens=max_prompt, max_full_tokens=max_full,
                  max_prompt_length=prompt_limit, max_seq_length=total,
                  arithmetic_review_count=len(flags), versions=versions,
                  reference_overrides_sha256=digest(HERE / 'p02_reference_overrides.json'),
                  reference_override_ids=sorted(map(int, overrides)),
                  demo_ids=DEMO_IDS, no_rows_filtered=True)
    existing = args.workdir / 'audit.json'
    if existing.exists():
        prior = json.loads(existing.read_text())
        for key in ['data_sha256', 'prompt_sha256', 'template_sha256', 'max_seq_length', 'reference_overrides_sha256']:
            if key in prior and prior[key] != report[key]:
                raise ValueError(f'Existing run audit differs at {key}; use a separate workdir.')
    write_json(existing, report)
    write_json(args.workdir / 'lengths.json', lengths)
    write_json(args.workdir / 'arithmetic_review.json', flags)
    with (args.workdir / 'prepared_train.jsonl').open('w', encoding='utf-8') as f:
        for item in prepared:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2), flush=True)


def config_for(ns, audit, work, smoke):
    cfg = ns['recipe_dic']
    cfg['model_config'].update(lora_rank=32, lora_alpha=32, max_seq_length=audit['max_seq_length'])
    cfg['dataset_config'] = {'train_size': 7473, 'full_train': True, 'data_sha256': audit['data_sha256']}
    shared = dict(seed=SEED, report_to='none', optim='adamw_torch', learning_rate=7e-5,
                  lr_scheduler_type='constant' if smoke else 'cosine',
                  warmup_ratio=0 if smoke else .05, max_grad_norm=1.,
                  fp16=not ns['use_bf16'], bf16=ns['use_bf16'],
                  logging_steps=1 if smoke else 5, logging_nan_inf_filter=False,
                  save_strategy='steps', save_total_limit=2, remove_unused_columns=False,
                  dataloader_num_workers=0)
    cfg['sft_config'] = dict(shared, output_dir=str(work / 'sft' / 'recovery'),
        max_steps=2 if smoke else 3000, save_steps=1 if smoke else 250,
        per_device_train_batch_size=2, gradient_accumulation_steps=8,
        max_length=audit['max_seq_length'], packing=False, dataset_kwargs={'skip_prepare_dataset': True})
    cfg['grpo_config'].update(shared)
    cfg['grpo_config'].update(output_dir=str(work / 'grpo' / 'recovery'),
        max_steps=3 if smoke else 2000, save_steps=1 if smoke else 200,
        learning_rate=5e-6, max_prompt_length=audit['max_prompt_length'],
        max_completion_length=320, num_generations=4, temperature=.85, top_p=.95,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        scale_rewards='group', num_iterations=1, reward_weights=[.5, 4., .25])
    cfg['sampling_params'].update(n=9, temperature=.5, top_p=.95, max_tokens=320)
    cfg['eval_config'].update(num_rounds=1, eval_model='lora', eval_target='lora')
    cfg['prompt_sha256'] = audit['prompt_sha256']
    cfg['reference_overrides_sha256'] = audit.get('reference_overrides_sha256')
    return cfg


def restore_adapter(model, path):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    saved = load_file(str(path / 'adapter_model.safetensors'))
    validate_adapter_keys(set(get_peft_model_state_dict(model)), set(saved))
    result = set_peft_model_state_dict(model, saved)
    missing = [k for k in result.missing_keys if '.lora_' in k]
    if result.unexpected_keys or missing:
        raise ValueError(f'Incomplete adapter: missing={missing}, unexpected={result.unexpected_keys}')


def validate_adapter_keys(expected, actual):
    if expected != actual:
        raise ValueError(f'Adapter key mismatch: missing={expected-actual}, extra={actual-expected}')


def needs_training(checkpoint, target):
    if checkpoint is None:
        return True
    step = json.loads((Path(checkpoint) / 'trainer_state.json').read_text())['global_step']
    if step > target:
        raise ValueError('Checkpoint exceeds the requested training budget.')
    return step < target


def committed_events(events, limit):
    return {event['step']: event['source_ids'] for event in events if event['step'] <= limit}


def adapter_digest(model, torch):
    fingerprint = sha256()
    for name, value in model.named_parameters():
        if value.requires_grad:
            if '.lora_' not in name or not torch.isfinite(value).all().item():
                raise ValueError(f'Unexpected or nonfinite trainable tensor: {name}')
            fingerprint.update(name.encode())
            fingerprint.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return fingerprint.hexdigest()


def stage(args):
    work = args.workdir
    audit = json.loads((work / 'audit.json').read_text())
    if audit['prompt_sha256'] != digest(args.prompt) or audit['template_sha256'] != digest(args.template):
        raise ValueError('Prompt or course notebook changed after audit.')
    with chdir(work):
        ns = course_namespace(args.template, model=True, total=audit['max_seq_length'])
        cfg = config_for(ns, audit, work, args.smoke)
        write_json(work / 'recipe.json', cfg)
        model, tokenizer, torch = ns['model'], ns['tokenizer'], ns['torch']
        def monitor_memory():
            peak = 0
            while True:
                free, total = torch.cuda.mem_get_info()
                peak = max(peak, (total - free) / 1024**2)
                write_json(work / f'{args.action}_memory.json', dict(visible_total_mib=total/1024**2,
                    sampled_peak_used_mib=peak, torch_allocated_peak_mib=torch.cuda.max_memory_allocated()/1024**2,
                    torch_reserved_peak_mib=torch.cuda.max_memory_reserved()/1024**2))
                time.sleep(.5)
        Thread(target=monitor_memory, daemon=True).start()
        prompt = args.prompt.read_text(encoding='utf-8-sig').strip()
        ns['system_prompt'] = prompt
        with (work / 'prepared_train.jsonl').open(encoding='utf-8') as f:
            rows = [json.loads(x) for x in f]
        from datasets import Dataset
        from transformers import TrainerCallback, DataCollatorForSeq2Seq
        from trl import SFTConfig, SFTTrainer
        action = args.action
        if action in ['grpo', 'probe']:
            restore_adapter(model, work / ('grpo' if action == 'probe' else 'sft') / 'final')
        if action in ['probe', 'eval']:
            ns['FastLanguageModel'].for_inference(model)
            final = work / 'grpo' / 'final'
            request = model.load_lora(str(final))
            if action == 'probe':
                q = max(rows, key=lambda x: len(x['input_ids']))
                # The saved adapter is reloaded through the course inference API.
                answer = model.fast_generate(tokenizer.apply_chat_template(q['prompt'], tokenize=False,
                    add_generation_prompt=True), sampling_params=ns['SamplingParams'](
                    **cfg['sampling_params'], seed=SEED), lora_request=request, use_tqdm=False)
                raw = [x.text for x in answer[0].outputs]
                if len(raw) != 9:
                    raise ValueError('Reloaded adapter did not return nine completions.')
                write_json(work / 'smoke_complete.json', dict(success=True, raw_responses=raw,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2))
                return
            test = ns['load_dataset']('openai/gsm8k', 'main', split='test')
            if len(test) != 1319:
                raise ValueError('Expected the full official test set.')
            ns['eval_cache_dir'] = str(work / 'evaluation' / 'raw_cache')
            ns['eval_cache_identity'] = sha256(json.dumps(dict(recipe=cfg,
                adapter_sha256=digest(final / 'adapter_model.safetensors')), sort_keys=True).encode()).hexdigest()
            ns['write_json'] = write_json
            nb = json.loads(args.template.read_text(encoding='utf-8-sig'))
            source = cached_solver_source(''.join(nb['cells'][64]['source']))
            exec(compile(source, '<student solver with durable responses>', 'exec'), ns)
            # Preserve both original evaluator definitions; select one round via configuration.
            ns['run_eval_for_targets']('lora', str(work / 'evaluation'), model, str(final),
                                       test, prompt, cfg)
            write_json(work / 'evaluation_complete.json', dict(success=True, rows=1319, rounds=1))
            return
        out = work / action
        out.mkdir(exist_ok=True)
        attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        coverage = (out / f'coverage_{attempt}.jsonl').open('a', encoding='utf-8', buffering=1)
        fetched = deque()
        pending = []
        # Stock Trainer callbacks observe progress; they do not change model methods.
        class Evidence(TrainerCallback):
            def on_substep_end(self, args, state, control, **kwargs):
                if action == 'sft':
                    pending.extend(fetched.popleft())
            def on_step_end(self, args, state, control, **kwargs):
                if action == 'sft':
                    pending.extend(fetched.popleft())
                coverage.write(json.dumps({'step': state.global_step, 'source_ids': list(pending)}) + '\n')
                pending.clear()
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs:
                    for key in ['loss', 'grad_norm']:
                        if key in logs and not math.isfinite(float(logs[key])):
                            raise ValueError(f'Nonfinite {key} at step {state.global_step}')
                    write_json(out / 'progress.json', dict(step=state.global_step, logs=logs,
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                        peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2))
            def on_save(self, args, state, control, **kwargs):
                source = Path(args.output_dir) / f'checkpoint-{state.global_step}'
                dest = out / 'lora_nodes' / f'step_{state.global_step:04d}'
                dest.mkdir(parents=True, exist_ok=True)
                for name in ['adapter_config.json', 'adapter_model.safetensors']:
                    shutil.copy2(source / name, dest / name)
                write_json(dest / 'evidence.json', dict(stage=action, step=state.global_step,
                                                       prompt_sha256=audit['prompt_sha256']))
        csv_path = out / f'training_stats_{attempt}.csv'
        callbacks = [ns['CSVLoggingCallback'](str(csv_path)), Evidence()]
        if action == 'sft':
            selected = sorted(rows, key=lambda x: len(x['input_ids']), reverse=True)[:32] if args.smoke else rows
            data = Dataset.from_list([{k: x[k] for k in ['source_id', 'input_ids', 'attention_mask', 'labels']}
                                      for x in selected])
            collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, pad_to_multiple_of=8)
            def collate(features):
                fetched.append([x['source_id'] for x in features])
                return collator([{k: v for k, v in x.items() if k != 'source_id'} for x in features])
            trainer = SFTTrainer(model=model, processing_class=tokenizer,
                args=SFTConfig(**cfg['sft_config']), train_dataset=data, data_collator=collate, callbacks=callbacks)
        else:
            ids = padded_ids(len(rows))
            if args.smoke:
                ids = sorted(range(len(rows)), key=lambda i: len(rows[i]['input_ids']), reverse=True)[:12]
            data = Dataset.from_list([{k: rows[i][k] for k in ['source_id', 'prompt', 'answer']} for i in ids])
            def tracked_correctness_reward(completions, answer, source_id, **kwargs):
                pending.extend(source_id)
                return ns['correctness_reward'](completions, answer, **kwargs)
            trainer = ns['GRPOTrainer'](model=model, processing_class=tokenizer,
                args=ns['GRPOConfig'](**cfg['grpo_config']), train_dataset=data,
                reward_funcs=[ns['format_reward'], tracked_correctness_reward, ns['equation_reward']],
                callbacks=callbacks)
        from transformers.trainer_utils import get_last_checkpoint
        recovery = get_last_checkpoint(str(out / 'recovery')) if (out / 'recovery').exists() else None
        expected = cfg['sft_config' if action == 'sft' else 'grpo_config']['max_steps']
        prior_step = json.loads((Path(recovery) / 'trainer_state.json').read_text())['global_step'] if recovery else 0
        prior_events = []
        for path in sorted(out.glob('coverage_*.jsonl')):
            for line in path.read_text().splitlines():
                prior_events.append(json.loads(line))
        committed = committed_events(prior_events, prior_step)
        # Resume from optimizer/scheduler/RNG state, retaining the original total schedule.
        before = adapter_digest(model, torch)
        if needs_training(recovery, expected):
            trainer.train(resume_from_checkpoint=recovery)
            if trainer.state.global_step != expected:
                raise ValueError(f'Expected {expected} updates, got {trainer.state.global_step}')
        else:
            restore_adapter(model, Path(recovery))
        after = adapter_digest(model, torch)
        if args.smoke and prior_step < expected and before == after:
            raise ValueError(f'{action} smoke did not change adapter weights.')
        model.save_lora(str(out / 'final'))
        coverage.close()
        seen = Counter()
        current = [json.loads(x) for x in (out / f'coverage_{attempt}.jsonl').read_text().splitlines()]
        committed.update(committed_events(current, expected))
        if set(committed) != set(range(1, expected + 1)):
            raise ValueError('Missing committed optimizer-step coverage evidence.')
        for ids in committed.values():
            seen.update(ids)
        write_json(out / 'committed_coverage.json', committed)
        if not args.smoke and set(seen) != set(range(7473)):
            raise ValueError(f'{action} only observed {len(seen)}/7473 sources.')
        write_json(out / 'complete.json', dict(step=expected, unique_sources=len(seen),
            before_sha256=before, after_sha256=after,
            coverage_events=sum(seen.values()), counts=seen,
            adapter_sha256=digest(out / 'final' / 'adapter_model.safetensors')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['diagnose', 'smoke', 'run', 'sft', 'grpo', 'probe', 'eval'])
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--template', type=Path, default=HERE / STUDENT)
    parser.add_argument('--prompt', type=Path, default=HERE / 'p02_five_rules_system_prompt.txt')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.workdir = args.workdir.resolve()
    args.template = args.template.resolve(strict=True)
    args.prompt = args.prompt.resolve(strict=True)
    args.workdir.mkdir(parents=True, exist_ok=True)
    if args.action in ['run', 'smoke']:
        mode = args.action
        if mode == 'run':
            smoke_dir = args.workdir.with_name(args.workdir.name + '_smoke')
            smoke = json.loads((smoke_dir / 'smoke_complete.json').read_text())
            if not smoke.get('success'):
                raise ValueError('The independent school-environment smoke test must pass first.')
            smoke_audit = json.loads((smoke_dir / 'audit.json').read_text())
            if smoke_audit['prompt_sha256'] != digest(args.prompt):
                raise ValueError('Smoke test used a different prompt.')
        marker = args.workdir / 'mode.json'
        if marker.exists() and json.loads(marker.read_text())['mode'] != mode:
            raise ValueError('Smoke and full training must use separate directories.')
        write_json(marker, {'mode': mode})
        actions = ['diagnose', 'sft', 'grpo', 'probe' if mode == 'smoke' else 'eval']
        for action in actions:
            complete = args.workdir / (f'{action}/complete.json' if action in ['sft', 'grpo'] else
                        'evaluation_complete.json' if action == 'eval' else 'smoke_complete.json')
            if action != 'diagnose' and complete.exists():
                print(f'Skipping completed {action}: {complete}', flush=True)
                continue
            command = [sys.executable, '-u', str(Path(__file__).resolve()), action,
                '--workdir', str(args.workdir), '--template', str(args.template), '--prompt', str(args.prompt)]
            if mode == 'smoke':
                command.append('--smoke')
            subprocess.run(command, check=True)
        return
    if args.action == 'diagnose':
        diagnose(args)
    else:
        stage(args)


if __name__ == '__main__':
    main()
