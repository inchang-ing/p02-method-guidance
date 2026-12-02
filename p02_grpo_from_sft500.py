"""One GRPO trajectory from audited SFT500, then fixed400 checkpoint diagnostics."""
import argparse
from collections import Counter
from contextlib import chdir, ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time
import zipfile

import p02_sft_checkpoint_trend as trend
import p02_stage_compare_full as stage
from p02_tiered_reward import tiered_equation_reward
from p02_dev_compare import load_extractor
from p02_fulltrain_report import memory_evidence, read_json
from p02_jhub import require

HERE=Path(__file__).resolve().parent
STEPS=tuple(range(100,2001,100))
INITIAL_SHA='2d4ac7cbbc659349041edeb15674c37947fa89686547599922396e0ba4cc87c5'
COHORT_SHA='c98ca51bcd47e9fe53086102137b22772233659954fe7de79465df76340a1bb6'
REWARD=dict(rule='tiered_target_and_reference_v1',correctness=2.,format=.5,arithmetic=[0.,.10,.25],maximum=2.75)


def require_initial_spec(spec):
    require(spec['stage']=='sft' and spec['step']==500
        and spec['relative_adapter_dir']=='sft/lora_nodes/step_0500'
        and spec['source_sha256']==INITIAL_SHA,'The initial checkpoint must be the exact audited SFT500.')


def training_recipe(original,work,inputs,smoke=False):
    require_initial_spec(inputs['initial_source'])
    stage.inference_signature(original)
    cfg=deepcopy(original);output=PurePosixPath(work.as_posix())
    cfg['sft_config'].update(max_steps=500,output_dir=str(output/'unused_sft_output'))
    cfg['grpo_config'].update(output_dir=str(output/'grpo/recovery'),max_steps=3 if smoke else 2000,
        save_steps=1 if smoke else 100,save_total_limit=2,
        lr_scheduler_type='constant' if smoke else 'cosine',warmup_ratio=0 if smoke else .05,
        logging_steps=1 if smoke else 5,reward_weights=[.5,2.,1.])
    cfg['source_checkpoint']=deepcopy(inputs['initial_source'])
    cfg['experiment_config']=dict(workdir=str(output),sft_training_performed=False,sft_start_step=500,
        grpo_steps=3 if smoke else 2000,save_interval=1 if smoke else 100,smoke=smoke,
        cohort_sha256=COHORT_SHA,initial_source_sha256=INITIAL_SHA,
        reward_rule='tiered_target_and_reference_v1',correctness_points=2.,format_points=.5,
        arithmetic_points=[0.,.10,.25],maximum_total_reward=2.75)
    stage.inference_signature(cfg)
    return cfg


def verify_coverage(committed,expected,full=True):
    require(set(committed)=={str(i) for i in range(1,expected+1)},'Missing committed optimizer updates.')
    require(all(len(ids)==16 and all(type(i) is int and 0<=i<7473 for i in ids)
                for ids in committed.values()),'Wrong GRPO generation/source coverage.')
    counts=Counter(i for ids in committed.values() for i in ids)
    require(not full or set(counts)==set(range(7473)),'Not every official training source participated.')
    require(all(n%4==0 for n in counts.values()),'Source events must count four completions per draw.')
    return counts


def rollout_rows(rows,ids):
    return [dict(source_id=rows[i]['source_id'],prompt=rows[i]['prompt'],answer=rows[i]['answer'],
                 worked_solution=rows[i]['response']) for i in ids]


def read_training_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def code_identity():
    return dict(entry_sha256=stage.digest(Path(__file__)),
        dependencies={name:stage.digest(HERE/name) for name in read_json(HERE/'p02_grpo_from_sft500_inputs.json')['dependencies']})


def record_training_preflight(root,value):
    require(0<=value['used_mib']<500 and 0<value['total_mib']<=16384,'GPU is not free within the course limit.')
    attempt=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    pin(root,root/f'training_gpu_preflight_{attempt}.json',value)
    if not (root/'training_gpu_before_load.json').exists():pin(root,root/'training_gpu_before_load.json',value)


def complete_recovery(path):
    require(path.is_dir() and path.name.startswith('checkpoint-'),'Not a Trainer recovery directory.')
    step=int(path.name.split('-')[-1])
    require(read_json(path/'trainer_state.json')['global_step']==step,'Recovery step differs from directory.')
    for name in ('adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth'):
        file=path/name
        require(file.is_file() and file.stat().st_size>0,'Incomplete Trainer recovery: '+name)
        if name.endswith(('.pt','.pth')):
            require(zipfile.is_zipfile(file),'Incomplete serialized Trainer state: '+name)
            with zipfile.ZipFile(file) as bundle:
                require(bundle.testzip() is None,'Corrupted serialized Trainer state: '+name)
    return step


def choose_recovery(root,published_step=0):
    valid=[]
    for path in root.glob('checkpoint-*'):
        try:valid.append((complete_recovery(path),path))
        except (ValueError,OSError,KeyError,zipfile.BadZipFile):continue
    eligible=[(step,path) for step,path in valid if step>=published_step]
    require(eligible or published_step==0,'No complete recovery can preserve all published nodes.')
    return max(eligible,key=lambda pair:pair[0])[1] if eligible else None


def verify_recovery_tail(root,step,interval):
    for expected in (step-interval,step):
        if expected>0:require(complete_recovery(root/f'checkpoint-{expected}')==expected,'Missing retained recovery tail.')


def require_smoke(args):
    from types import SimpleNamespace
    root=args.workdir.with_name(args.workdir.name+'_smoke')
    require((root/'probe_complete.json').exists(),'The matching smoke training and native reload must pass first.')
    smoke=SimpleNamespace(**vars(args));smoke.workdir=root;smoke.smoke=True
    require(read_json(root/'inputs.json')==args.inputs and read_json(root/'code_identity.json')==code_identity(),
        'The smoke belongs to another candidate, reward or code version.')
    verify_training(smoke)
    result=read_json(root/'probe_complete.json');spec=read_json(root/'grpo/nodes.json')['3']
    require(result['success'] and len(result['raw_responses'])==9 and all(t.strip() for t in result['raw_responses'])
        and result['native_export']['source_sha256']==spec['source_sha256']
        and result['native_export']['inference_sha256']==stage.digest(root/'probe_inference/final/adapter_model.safetensors'),
        'The smoke native-reload proof changed.')


def verify_adapter_config(folder):
    cfg=read_json(folder/'adapter_config.json')
    require(cfg['r']==cfg['lora_alpha']==32 and set(cfg['target_modules'])==set(stage.MODULES)
        and not cfg.get('use_rslora',False) and cfg.get('lora_dropout',0)==0
        and cfg.get('bias','none')=='none','Unexpected LoRA configuration.')


def verify_node(work,step,inputs,recipe_sha,published):
    require(step in STEPS and str(step) in published,'Missing requested GRPO checkpoint.')
    spec=published[str(step)];relative=f'grpo/lora_nodes/step_{step:04d}'
    require(spec['stage']=='grpo' and spec['step']==step and spec['sft_step']==500
        and spec['relative_adapter_dir']==relative and spec['initial_source_sha256']==INITIAL_SHA
        and spec['training_recipe_sha256']==recipe_sha,'Checkpoint belongs to another trajectory or step.')
    require_initial_spec(inputs['initial_source'])
    folder=stage.writable_path(work,work/relative)
    require(stage.digest(folder/'adapter_model.safetensors')==spec['source_sha256']
        and stage.digest(folder/'evidence.json')==spec['evidence_sha256'],'Checkpoint files changed.')
    require(read_json(folder/'evidence.json')==dict(stage='grpo',step=step,prompt_sha256=stage.PROMPT_SHA,
        initial_source_sha256=INITIAL_SHA,training_recipe_sha256=recipe_sha),'Wrong saved checkpoint evidence.')
    verify_adapter_config(folder)
    return folder


def select_best(records):
    require(len(records)==21 and {r['step'] for r in records}=={0,*STEPS},'All20 nodes and the baseline are required.')
    keys=('solve_rate','completion_accuracy','format_rate')
    require(all(type(r['summary'][key]) in (int,float) and math.isfinite(r['summary'][key])
                and 0<=r['summary'][key]<=1 for r in records for key in keys),'Invalid checkpoint metric.')
    rank=lambda r:tuple(r['summary'][key] for key in keys)+(-r['step'],)
    primary=max(records,key=rank);grpo=max((r for r in records if r['step']),key=rank)
    return dict(primary_step=primary['step'],best_grpo_only_step=grpo['step'],
        exceeds_baseline_rs=primary['summary']['solve_rate']>next(r for r in records if r['step']==0)['summary']['solve_rate'],
        best_by_metric={key:dict(step=max(records,key=lambda r:(r['summary'][key],-r['step']))['step'],
            value=max(r['summary'][key] for r in records)) for key in keys})


def evaluation_recipe(original,work,step,spec,native_sha,cohort_sha):
    cfg=stage.build_recipe(original,work,f'grpo_from_sft500_{step:04d}',spec,native_sha)
    cfg['dataset_config']['eval_size']=400
    cfg['diagnostic_cohort_sha256']=cohort_sha
    return cfg


def pin(root,path,value):
    stage.writable_path(root,path)
    trend.pin(path,value,root)


def copy_immutable(root,source,target):
    stage.writable_path(root,target)
    if target.exists():
        require(stage.digest(target)==stage.digest(source),'An existing input/checkpoint cannot be overwritten.')
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    staged=stage.writable_path(root,target.with_suffix(target.suffix+'.tmp'))
    shutil.copy2(source,staged);staged.replace(target)


def load_core(args):
    spec=importlib.util.spec_from_file_location('p02_verified_training_core',args.course_code/'p02_fulltrain_3232.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def locks(args):
    stack=ExitStack()
    try:
        # Same ordering as the existing trend runner: old trend, then prior full comparison.
        for path in (args.workdir/'generation.lock',args.old_trend/'generation.lock',args.prior_root/'generation.lock'):
            stack.enter_context(stage.exclusive_lock(path))
        return stack
    except BaseException:
        stack.close();raise


def validate_inputs(args):
    require(args.inputs['max_grpo_steps']==2000 and args.inputs['save_interval']==100
        and args.inputs['sft_training_performed'] is False,'Training scope changed.')
    require(args.inputs['reward']==REWARD,'Reward rules or weights changed.')
    require_initial_spec(args.inputs['initial_source'])
    require(args.inputs['cohort_sha256']==stage.digest(args.cohort_path)==COHORT_SHA,'The400-question cohort changed.')
    require(stage.digest(args.course_code/'p02_fulltrain_3232.py')==stage.CORE_SHA
        and stage.digest(args.template)==stage.TEMPLATE_SHA and stage.digest(args.prompt)==stage.PROMPT_SHA,
        'Frozen course sources changed.')
    for folder,files in ((args.source_root,args.inputs['data_files']),(args.course_code,args.inputs['course_files'])):
        for name,spec in files.items():
            path=(folder/name).resolve()
            require(path.is_relative_to(folder.resolve()) and path.stat().st_size==spec['bytes']
                and stage.digest(path)==spec['sha256'],'An audited data/course dependency changed.')
    for name,value in args.inputs['dependencies'].items():
        require(stage.digest(HERE/name)==value,'A deployed dependency changed.')
    trend.source_for(args.source_root,args.inputs['initial_source'],expected_step=500)
    args.original=read_json(args.source_root/'recipe.json')
    stage.inference_signature(args.original)


def prepare(args):
    args.workdir.mkdir(parents=True,exist_ok=True);stage.validate_stage_paths(args.workdir)
    for name in ('audit.json','prepared_train.jsonl'):
        copy_immutable(args.workdir,args.source_root/name,args.workdir/name)
    source=args.source_root/args.inputs['initial_source']['relative_adapter_dir']
    for name in ('adapter_config.json','adapter_model.safetensors','evidence.json'):
        copy_immutable(args.workdir,source/name,args.workdir/'initial_adapter'/name)
    pin(args.workdir,args.workdir/'inputs.json',args.inputs)
    pin(args.workdir,args.workdir/'code_identity.json',code_identity())
    pin(args.workdir,args.workdir/'recipe.json',training_recipe(args.original,args.workdir,args.inputs,args.smoke))


def restore_training_source(core,model,source):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    saved=load_file(str(source/'adapter_model.safetensors'),device='cpu')
    core.restore_adapter(model,source);actual=get_peft_model_state_dict(model)
    require(actual.keys()==saved.keys() and len(saved)==392
        and sum(x.numel() for x in saved.values())==36929536,'Wrong SFT500 parameter structure.')
    require(all(x.dtype==torch.float32 and torch.isfinite(x).all().item()
                and actual[key].dtype==torch.float32 and torch.equal(actual[key].cpu(),x)
                for key,x in saved.items()),'The training source was rounded, corrupted or incompletely restored.')
    return dict(source_sha256=stage.digest(source/'adapter_model.safetensors'),exact_restore=True,
        dtype='torch.float32',tensors=392,parameters=36929536)


def publish_node(args,checkpoint,step):
    import torch
    from safetensors.torch import load_file
    root=args.workdir;out=root/'grpo';dest=out/'lora_nodes'/f'step_{step:04d}'
    for name in ('adapter_model.safetensors','adapter_config.json'):
        copy_immutable(root,checkpoint/name,dest/name)
    verify_adapter_config(dest)
    tensors=load_file(str(dest/'adapter_model.safetensors'),device='cpu')
    require(len(tensors)==392 and sum(t.numel() for t in tensors.values())==36929536
        and all(t.is_floating_point() and torch.isfinite(t).all().item() for t in tensors.values()),
        'A saved adapter has invalid tensors.')
    recipe_sha=stage.digest(root/'recipe.json')
    pin(root,dest/'evidence.json',dict(stage='grpo',step=step,prompt_sha256=stage.PROMPT_SHA,
        initial_source_sha256=INITIAL_SHA,training_recipe_sha256=recipe_sha))
    spec=dict(stage='grpo',step=step,sft_step=500,relative_adapter_dir=f'grpo/lora_nodes/step_{step:04d}',
        source_sha256=stage.digest(dest/'adapter_model.safetensors'),evidence_sha256=stage.digest(dest/'evidence.json'),
        initial_source_sha256=INITIAL_SHA,training_recipe_sha256=recipe_sha)
    path=out/'nodes.json';nodes=read_json(path) if path.exists() else {}
    require(str(step) not in nodes or nodes[str(step)]==spec,'An already published checkpoint changed.')
    nodes[str(step)]=spec;stage.store(path,nodes,root=root)


def sealed_nodes(args,marker=None):
    root=args.workdir;cfg=read_json(root/'recipe.json')
    if marker is None:marker=read_json(root/'grpo/complete.json')
    require(cfg==training_recipe(args.original,PurePosixPath(cfg['experiment_config']['workdir']),args.inputs,args.smoke),
        'The training recipe changed.')
    require(marker['step']==(3 if args.smoke else 2000) and marker['initial_source_sha256']==INITIAL_SHA
        and marker['training_recipe_sha256']==stage.digest(root/'recipe.json')
        and marker['nodes_sha256']==stage.digest(root/'grpo/nodes.json')
        and marker['input_manifest_sha256']==stage.digest(root/'inputs.json'), 'Unsealed or mismatched training result.')
    nodes=read_json(root/'grpo/nodes.json')
    require(set(nodes)=={str(i) for i in ((1,2,3) if args.smoke else STEPS)},'Training did not retain every required node.')
    return nodes


def verify_training(args,marker=None):
    from safetensors.torch import load_file
    root=args.workdir
    if marker is None:marker=read_json(root/'grpo/complete.json')
    nodes=sealed_nodes(args,marker)
    require(read_json(root/'code_identity.json')==code_identity(),'Training code differs from its sealed identity.')
    counts=verify_coverage(read_json(root/'grpo/committed_coverage.json'),marker['step'],not args.smoke)
    require(marker['counts']=={str(i):n for i,n in counts.items()}
        and marker['coverage_events']==sum(counts.values())
        and marker['adapter_sha256']==stage.digest(root/'grpo/final/adapter_model.safetensors')
        and marker['before_sha256']!=marker['after_sha256'],'Training coverage, final weights or update evidence differs.')
    final_step=marker['step'];node=root/nodes[str(final_step)]['relative_adapter_dir']
    final_export=read_json(root/'grpo/final_export.json')
    require(final_export['exact_peft_restore'] and final_export['source_sha256']==nodes[str(final_step)]['source_sha256']
        and final_export['inference_sha256']==marker['adapter_sha256'],'Final native export is not bound to the last node.')
    stage.verify_native_tensors(load_file(str(node/'adapter_model.safetensors'),device='cpu'),
        load_file(str(root/'grpo/final/adapter_model.safetensors'),device='cpu'))
    memory_evidence(root,'grpo')
    verify_recovery_tail(root/'grpo/recovery',marker['step'],1 if args.smoke else 100)
    if not args.smoke:
        for step in STEPS:verify_node(root,step,args.inputs,marker['training_recipe_sha256'],nodes)
    return marker


def commit_training(args,marker):
    verify_training(args,marker)
    pin(args.workdir,args.workdir/'grpo/complete.json',marker)


def train(args):
    if not args.smoke:require_smoke(args)
    with locks(args):
        prepare(args)
        root=args.workdir;out=root/'grpo';out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():
            verify_training(args);print('Verified existing completed GRPO training; no model loaded.',flush=True);return
        record_training_preflight(root,trend.gpu_preflight())
        core=load_core(args);cfg=read_json(root/'recipe.json')
        with chdir(root):
            ns=core.course_namespace(args.template,model=True,total=1152)
            model,tokenizer,torch=ns['model'],ns['tokenizer'],ns['torch']
            trend.validate_loaded_model(ns['recipe_dic'],args.original)
            require(next(p for n,p in model.named_parameters() if '.lora_' not in n).dtype==torch.bfloat16,
                'The frozen backbone is not BF16.')
            proof=restore_training_source(core,model,root/'initial_adapter')
            pin(root,root/'initial_restore.json',proof)
            ns['FastLanguageModel'].for_training(model)
            rows=read_training_rows(root/'prepared_train.jsonl')
            require([r['source_id'] for r in rows]==list(range(7473)),'Prepared training source order changed.')
            from datasets import Dataset
            from transformers import TrainerCallback
            ids=core.padded_ids(len(rows))
            if args.smoke:ids=sorted(range(len(rows)),key=lambda i:len(rows[i]['input_ids']),reverse=True)[:12]
            data=Dataset.from_list(rollout_rows(rows,ids))
            attempt=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            journal=(out/f'coverage_{attempt}.jsonl').open('a',encoding='utf-8',buffering=1)
            pending=[]
            def correctness(completions,answer,source_id,**kwargs):
                pending.extend(source_id)
                return ns['correctness_reward'](completions,answer,**kwargs)
            def process_arithmetic(completions,answer,worked_solution,**kwargs):
                return tiered_equation_reward(completions,answer,worked_solution,
                    correctness=ns['correctness_reward'],shape=ns['exact_structure'],check=ns['checked_equation'])
            outer=args
            class Evidence(TrainerCallback):
                def on_step_end(self,args,state,control,**kwargs):
                    journal.write(json.dumps(dict(step=state.global_step,source_ids=list(pending)))+'\n');pending.clear()
                def on_log(self,args,state,control,logs=None,**kwargs):
                    if logs:
                        require(all(key not in logs or math.isfinite(float(logs[key])) for key in ('loss','grad_norm')),
                            'Nonfinite training loss or gradient.')
                        stage.store(out/'progress.json',dict(step=state.global_step,logs=logs),root=root)
                def on_save(self,args,state,control,**kwargs):
                    publish_node(outer,Path(args.output_dir)/f'checkpoint-{state.global_step}',state.global_step)
            published=read_json(out/'nodes.json') if (out/'nodes.json').exists() else {}
            recovery=choose_recovery(out/'recovery',max(map(int,published),default=0))
            previous=read_json(Path(recovery)/'trainer_state.json')['global_step'] if recovery else 0
            require(previous<=cfg['grpo_config']['max_steps'],'Recovery exceeds the fixed2000-update budget.')
            interval=cfg['grpo_config']['save_steps']
            for checkpoint in sorted((out/'recovery').glob('checkpoint-*')):
                try:step=complete_recovery(checkpoint)
                except (ValueError,OSError,KeyError,zipfile.BadZipFile):continue
                if step<=previous and step%interval==0:publish_node(args,checkpoint,step)
            published=read_json(out/'nodes.json') if (out/'nodes.json').exists() else {}
            require(set(published)=={str(i) for i in range(interval,previous+1,interval)},
                'Recovery cannot preserve a continuous prefix of all required nodes.')
            committed={}
            for path in sorted(out.glob('coverage_*.jsonl')):
                for line in path.read_text().splitlines():
                    row=json.loads(line)
                    if row['step']<=previous:committed[str(row['step'])]=row['source_ids']
            trainer=ns['GRPOTrainer'](model=model,processing_class=tokenizer,
                args=ns['GRPOConfig'](**cfg['grpo_config']),train_dataset=data,
                reward_funcs=[ns['format_reward'],correctness,process_arithmetic],
                callbacks=[ns['CSVLoggingCallback'](str(out/f'training_stats_{attempt}.csv')),Evidence()])
            before=core.adapter_digest(model,torch);started=time.monotonic()
            with stage.MemoryMonitor(torch,root/'grpo_memory.json'):
                if previous<cfg['grpo_config']['max_steps']:trainer.train(resume_from_checkpoint=recovery)
                else:core.restore_adapter(model,Path(recovery))
                expected=cfg['grpo_config']['max_steps']
                require(trainer.state.global_step==expected or previous==expected,'GRPO ended before its requested updates.')
                after=core.adapter_digest(model,torch)
                require(before!=after,'GRPO did not change the SFT500 weights.')
                publish_node(args,out/'recovery'/f'checkpoint-{expected}',expected)
                final=out/'final'
                export=stage.native_export(model,out/'recovery'/f'checkpoint-{expected}',final)
                pin(root,out/'final_export.json',export)
            journal.close()
            for line in (out/f'coverage_{attempt}.jsonl').read_text().splitlines():
                row=json.loads(line);committed[str(row['step'])]=row['source_ids']
            counts=verify_coverage(committed,expected,not args.smoke)
            pin(root,out/'committed_coverage.json',committed)
            marker=dict(step=expected,initial_source_sha256=INITIAL_SHA,before_sha256=before,after_sha256=after,
                unique_sources=len(counts),coverage_events=sum(counts.values()),counts={str(i):n for i,n in counts.items()},
                adapter_sha256=stage.digest(final/'adapter_model.safetensors'),
                training_recipe_sha256=stage.digest(root/'recipe.json'),nodes_sha256=stage.digest(out/'nodes.json'),
                input_manifest_sha256=stage.digest(root/'inputs.json'),elapsed_seconds=time.monotonic()-started)
            marker['timing_scope']='This process attempt including training/resume and export; earlier attempts excluded.'
            commit_training(args,marker)
            print(json.dumps(dict(training_complete=True,step=expected,sources=len(counts))),flush=True)


def reference(args):
    value=args.inputs['reference']
    fake_manifest=dict(reused_sft3000=value,sources={'3000':{'source_sha256':value['native_adapter_sha256']}})
    from types import SimpleNamespace
    return trend.full_baseline(SimpleNamespace(manifest=fake_manifest,prior_root=args.prior_root,cohort=args.cohort))


def baseline(args):
    spec=args.inputs['baseline'];path=args.old_trend/spec['relative_result_path']
    require(stage.digest(path)==spec['results_sha256'],'The exact SFT500 baseline changed.')
    block=read_json(path)
    require(block['step']==500 and block['source_checkpoint']==args.inputs['initial_source']
        and block['native_export']['inference_sha256']==spec['native_sha256']
        and block['native_export']['source_sha256']==INITIAL_SHA,'Wrong baseline source/precision.')
    full=reference(args)
    summary=trend.diagnostic_metrics(block['results'],args.cohort,full['results'],load_extractor(args.template))
    require(summary==spec['summary']==block['summary'],'The reused baseline metrics changed.')
    value=dict(step=0,sft_step=500,reused=True,new_generation_requests=0,source_checkpoint=args.inputs['initial_source'],
        provenance=spec,cohort_sha256=COHORT_SHA,summary=summary,results=block['results'])
    work=args.workdir/'evaluation/step_0000';work.mkdir(parents=True,exist_ok=True)
    pin(args.workdir,work/'results.json',value)
    pin(args.workdir,work/'complete.json',dict(success=True,step=0,rows=400,reused=True))
    return value


def preflight_indices(args):
    lengths=read_json(args.prior_root/'sft_3000/input_lengths.json');ids=args.cohort['original_test_indices']
    longest=max(ids,key=lambda i:lengths[i])
    return [ids[0],longest if longest!=ids[0] else ids[1]]


def verify_point(args,step):
    work=args.workdir/'evaluation'/f'step_{step:04d}';stage.validate_stage_paths(work)
    nodes=sealed_nodes(args);training=read_json(args.workdir/'recipe.json');spec=nodes[str(step)]
    source=verify_node(args.workdir,step,args.inputs,stage.digest(args.workdir/'recipe.json'),nodes)
    adapter=work/'inference/final/adapter_model.safetensors';cfg=read_json(work/'recipe.json')
    expected=evaluation_recipe(training,PurePosixPath(cfg['stage_evaluation_config']['output_dir']),step,spec,stage.digest(adapter),COHORT_SHA)
    require(cfg==expected,'Diagnostic configuration changed.')
    stage.validate_native_copy(source,work,cfg)
    export=read_json(work/'inference_export.json')
    require(export['exact_peft_restore'] and export['source_sha256']==spec['source_sha256']
        and export['inference_sha256']==stage.digest(adapter),'The actual native export differs.')
    full=reference(args);ids=args.cohort['original_test_indices'];identity=trend.identity_for(cfg,stage.digest(adapter))
    cache=work/'evaluation/raw_cache'
    require({p.name for p in cache.glob('*.json')}=={f'{3407+1000*i}.json' for i in ids},'Missing or extra raw requests.')
    rows=[]
    for i in ids:
        row=deepcopy(trend.validate_cached(read_json(cache/f'{3407+1000*i}.json'),identity,i,full['results'][i]))
        row['official_test_index']=i;rows.append(row)
    preflight=read_json(work/'preflight.json')
    require(preflight==dict(successful=True,official_test_indices=preflight_indices(args),reused_by_diagnostic=True),'Missing preflight.')
    require(all('error_message' not in rows[ids.index(i)] and all(t.strip() for t in rows[ids.index(i)]['response'])
                for i in preflight_indices(args)),'Preflight has a recorded failure or empty completion.')
    previous=read_json(args.prior_root/'sft_3000/input_lengths.json');lengths=read_json(work/'input_lengths.json')
    require(lengths==[previous[i] for i in ids] and max(lengths)+320<=1152,'Input lengths or capacity changed.')
    gpu=read_json(work/'gpu_before_load.json')
    require(0<=gpu['used_mib']<500 and 0<gpu['total_mib']<=16384,'Missing GPU availability proof.')
    timing=read_json(work/'timing.json')
    require(timing['status']=='complete' and math.isfinite(timing['elapsed_seconds']) and timing['elapsed_seconds']>=0,'Incomplete timing evidence.')
    summary=trend.diagnostic_metrics(rows,args.cohort,full['results'],load_extractor(args.template))
    return dict(step=step,sft_step=500,reused=False,new_generation_requests=400,cohort_sha256=COHORT_SHA,
        source_checkpoint=spec,cache_identity=identity,native_export=export,gpu_before_load=gpu,
        memory=memory_evidence(work,'eval'),timing=timing,summary=summary,results=rows)


def commit_point(args,step):
    work=args.workdir/'evaluation'/f'step_{step:04d}';result=verify_point(args,step)
    marker=dict(success=True,step=step,rows=400,reused=False)
    pin(args.workdir,work/'results.json',result);pin(args.workdir,work/'complete.json',marker)
    return result


def recover_point(args,step):
    work=args.workdir/'evaluation'/f'step_{step:04d}'
    results=(work/'results.json').exists()
    timed=(work/'timing.json').exists() and read_json(work/'timing.json')['status']=='complete'
    if results or timed:
        commit_point(args,step)
        print(f'GRPO{step}: verified persisted result and completed publication; no model loaded.',flush=True)
        return True
    return False


def archive_failed_preflight(work,identity,index,reference):
    file=work/'evaluation/raw_cache'/f'{3407+1000*index}.json'
    if not file.exists():return
    row=trend.validate_cached(read_json(file),identity,index,reference)
    if 'error_message' in row or not all(text.strip() for text in row['response']):
        dest=work/'evaluation/preflight_failures'/f'{3407+1000*index}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}.json'
        stage.writable_path(work,dest);dest.parent.mkdir(parents=True,exist_ok=True)
        file.replace(dest)


def point(args,step):
    require(step in STEPS,'Unknown GRPO evaluation step.')
    with locks(args):
        nodes=sealed_nodes(args);spec=nodes[str(step)]
        source=verify_node(args.workdir,step,args.inputs,stage.digest(args.workdir/'recipe.json'),nodes)
        work=args.workdir/'evaluation'/f'step_{step:04d}';work.mkdir(parents=True,exist_ok=True)
        stage.validate_stage_paths(work)
        if recover_point(args,step):return
        if (work/'complete.json').exists():
            commit_point(args,step);print(f'GRPO{step}: verified existing400; no model loaded.',flush=True);return
        started=time.monotonic();started_utc=datetime.now(timezone.utc).isoformat()
        stage.store(work/'gpu_before_load.json',trend.gpu_preflight(),root=work)
        stage.store(work/'timing.json',dict(status='running',started_utc=started_utc),root=work)
        core=load_core(args);full=reference(args);ids=args.cohort['original_test_indices']
        with chdir(work):
            ns=core.course_namespace(args.template,model=True,total=1152)
            model,tokenizer,torch=ns['model'],ns['tokenizer'],ns['torch']
            trend.validate_loaded_model(ns['recipe_dic'],args.original)
            require(next(p for n,p in model.named_parameters() if '.lora_' not in n).dtype==torch.bfloat16,'Wrong backbone dtype.')
            ns['FastLanguageModel'].for_inference(model)
            (work/'inference').mkdir(exist_ok=True)
            with stage.MemoryMonitor(torch,work/'eval_memory.json'):
                proof=stage.native_export(model,source,work/'inference/final')
                pin(args.workdir,work/'inference_export.json',proof)
                cfg=evaluation_recipe(read_json(args.workdir/'recipe.json'),work,step,spec,proof['inference_sha256'],COHORT_SHA)
                pin(args.workdir,work/'recipe.json',cfg)
                test=ns['load_dataset']('openai/gsm8k','main',split='test')
                require([r['question'] for r in test]==[r['question'] for r in full['results']],'Official questions/order changed.')
                prompt=args.prompt.read_text(encoding='utf-8-sig').strip()
                lengths=[len(tokenizer.apply_chat_template([dict(role='system',content=prompt),dict(role='user',content=test[i]['question'])],tokenize=True,add_generation_prompt=True)) for i in ids]
                previous=read_json(args.prior_root/'sft_3000/input_lengths.json')
                require(lengths==[previous[i] for i in ids] and max(lengths)+320<=1152,'A diagnostic question would be truncated.')
                pin(args.workdir,work/'input_lengths.json',lengths)
                ns['recipe_dic'],ns['system_prompt']=cfg,prompt
                ns['eval_cache_dir']=str(work/'evaluation/raw_cache')
                ns['eval_cache_identity']=trend.identity_for(cfg,proof['inference_sha256'])
                ns['write_json']=lambda path,value:stage.store(path,value,root=work)
                notebook=read_json(args.template)
                exec(compile(core.cached_solver_source(''.join(notebook['cells'][64]['source'])),
                    '<student-owned durable diagnostic solver>','exec'),ns)
                request=model.load_lora(str(work/'inference/final'))
                for i in preflight_indices(args):
                    archive_failed_preflight(work,ns['eval_cache_identity'],i,full['results'][i])
                    row=ns['solve_single_problem'](test[i],prompt,model,cfg['sampling_params'],request,request_seed=3407+1000*i)
                    trend.validate_row(row,i,full['results'][i])
                    require('error_message' not in row and all(t.strip() for t in row['response']),'Native preflight failed.')
                pin(args.workdir,work/'preflight.json',dict(successful=True,official_test_indices=preflight_indices(args),reused_by_diagnostic=True))
                for position,i in enumerate(ids,1):
                    row=ns['solve_single_problem'](test[i],prompt,model,cfg['sampling_params'],request,request_seed=3407+1000*i)
                    trend.validate_row(row,i,full['results'][i])
                    if position%20==0:
                        stage.store(work/'progress.json',dict(step=step,completed=position,total=400),root=work)
                        print(f'GRPO{step}: {position}/400 persisted',flush=True)
        stage.store(work/'timing.json',dict(status='complete',started_utc=started_utc,
            finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
            scope='Current process including model loading, preflight and generation/cache reads.'),root=work)
        result=commit_point(args,step);print(json.dumps(dict(step=step,summary=result['summary'])),flush=True)


def probe(args):
    from safetensors.torch import load_file
    with locks(args):
        require(args.smoke,'Probe uses only the separate smoke experiment.')
        verify_training(args)
        if (args.workdir/'probe_complete.json').exists():
            saved=read_json(args.workdir/'probe_complete.json')
            source=args.workdir/'grpo/lora_nodes/step_0003/adapter_model.safetensors'
            native=args.workdir/'probe_inference/final/adapter_model.safetensors'
            require(saved['success'] and len(saved['raw_responses'])==9 and all(t.strip() for t in saved['raw_responses'])
                and saved['native_export']['source_sha256']==stage.digest(source)
                and saved['native_export']['inference_sha256']==stage.digest(native),'Completed smoke proof changed.')
            stage.verify_native_tensors(load_file(str(source),device='cpu'),load_file(str(native),device='cpu'))
            print('Verified existing completed nine-completion smoke reload.',flush=True);return
        trend.gpu_preflight();core=load_core(args)
        with chdir(args.workdir):
            ns=core.course_namespace(args.template,model=True,total=1152)
            model,tokenizer=ns['model'],ns['tokenizer'];ns['FastLanguageModel'].for_inference(model)
            source=args.workdir/'grpo/lora_nodes/step_0003'
            (args.workdir/'probe_inference').mkdir(exist_ok=True)
            proof=stage.native_export(model,source,args.workdir/'probe_inference/final')
            rows=read_training_rows(args.workdir/'prepared_train.jsonl')
            row=max(rows,key=lambda x:len(x['input_ids']));request=model.load_lora(str(args.workdir/'probe_inference/final'))
            generated=model.fast_generate(tokenizer.apply_chat_template(row['prompt'],tokenize=False,add_generation_prompt=True),
                sampling_params=ns['SamplingParams'](**stage.SAMPLING,seed=3407),lora_request=request,use_tqdm=False)
            texts=[x.text for x in generated[0].outputs]
            require(len(texts)==9 and all(t.strip() for t in texts),'Smoke native reload did not return nine raw completions.')
            pin(args.workdir,args.workdir/'probe_complete.json',dict(success=True,source_id=row['source_id'],raw_responses=texts,native_export=proof))


def summarize(args):
    with locks(args):
        verify_training(args);records=[baseline(args)]+[commit_point(args,step) for step in STEPS]
        selected=select_best(records);extractor=load_extractor(args.template)
        values=[dict(step=r['step'],**r['summary'],reused=r['reused'],
            elapsed_seconds=None if r['reused'] else r['timing']['elapsed_seconds'],
            peak_used_mib=None if r['reused'] else r['memory']['sampled_peak_used_mib']) for r in records]
        result=dict(scope='One GRPO trajectory from SFT500; post-hoc official-test development comparison.',
            cohort=args.cohort,sft_start_step=500,points=values,selection=selected,new_requests=8000,reused_requests=400,
            paired_baseline_to_point={str(r['step']):stage.paired_comparison(records[0]['results'],r['results'],extractor) for r in records[1:]})
        pin(args.workdir,args.workdir/'comparison.json',result)
        pin(args.workdir,args.workdir/'selected_checkpoint.json',dict(**selected,
            selected_source=records[(0,*STEPS).index(selected['primary_step'])]['source_checkpoint'],
            rule='Highest Rs, then Rc, then Rf, then earliest step; baseline included.',
            not_independent_validation=True,prior_submission_replaced=False))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True)
        for ax,key in zip(axes,('solve_rate','completion_accuracy','format_rate')):
            ax.plot([r['step'] for r in values],[100*r[key] for r in values],'o-')
            ax.axhline(100*values[0][key],ls='--',color='gray',label='SFT500 baseline')
            ax.set(title=key,xlabel='Additional GRPO optimizer updates',ylabel='Percent');ax.grid(alpha=.25);ax.legend()
        fig.suptitle('Same400 official-test development questions; nine samples each; SFT500 start')
        fig.savefig(args.workdir/'checkpoint_trend.png',dpi=200);plt.close(fig)
        lines=['# GRPO from SFT500: checkpoint comparison','','Same fixed400 questions and original-index seeds, n9/T0.5/top_p0.95/max_tokens320. '
            'Step0 reuses the exact audited SFT500 answers. This is post-hoc official-test development, not independent validation.','',
            '| GRPO updates | Rs | Rc | Rf | All9 wrong | Errors | Seconds | Peak MiB |','|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in values:
            elapsed='Reused; N/A' if r['reused'] else f"{r['elapsed_seconds']:.1f}"
            memory='Reused; N/A' if r['reused'] else f"{r['peak_used_mib']:.1f}"
            lines.append(f"| {r['step']} | {r['solve_rate']:.2%} ({r['correct']}/400) | {r['completion_accuracy']:.2%} | "
                f"{r['format_rate']:.2%} | {r['all_wrong']} | {r['num_errors']} | {elapsed} | {memory} |")
        lines+=['',f"Primary best observed checkpoint: {selected['primary_step']} additional GRPO updates. "
            f"Best GRPO-only checkpoint: {selected['best_grpo_only_step']}. No prior submission was replaced.",'',
            '![Actual checkpoint trend](checkpoint_trend.png)','',
            'All checkpoints share one continuous2000-update cosine schedule. Choosing among21 outcomes introduces selection bias. '
            'No full1319-question round or final four-round submission evaluation was added.']
        (args.workdir/'comparison_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        pin(args.workdir,args.workdir/'complete.json',dict(success=True,steps=[0,*STEPS],problems_each=400,new_requests=8000,reused_requests=400,sft_start_step=500))
        print(json.dumps(selected),flush=True)


def command(args,action,work=None,smoke=False,step=None):
    result=[sys.executable,'-u',str(Path(__file__).resolve()),action,'--workdir',str(work or args.workdir)]
    for name in ('source_root','course_code','old_trend','prior_root','inputs_path','cohort_path'):
        result+=['--'+name.replace('_','-'),str(getattr(args,name))]
    if smoke:result.append('--smoke')
    if step is not None:result+=['--step',str(step)]
    return result


def run(args):
    with stage.exclusive_lock(args.workdir/'supervisor.lock'):
        prepare(args);baseline(args)
        smoke=args.workdir.with_name(args.workdir.name+'_smoke')
        for action in ('train','probe'):
            stage.store(args.workdir/'supervisor_status.json',dict(phase='smoke_'+action,updated_utc=datetime.now(timezone.utc).isoformat()),root=args.workdir)
            subprocess.run(command(args,action,work=smoke,smoke=True),check=True)
        require(read_json(smoke/'probe_complete.json')['success'],'The real school smoke test has not passed.')
        stage.store(args.workdir/'supervisor_status.json',dict(phase='training',updated_utc=datetime.now(timezone.utc).isoformat()),root=args.workdir)
        subprocess.run(command(args,'train'),check=True)
        verify_training(args)
        for step in STEPS:
            stage.store(args.workdir/'supervisor_status.json',dict(phase='evaluation',step=step,updated_utc=datetime.now(timezone.utc).isoformat()),root=args.workdir)
            with (args.workdir/f'eval_{step:04d}.log').open('a',encoding='utf-8') as log:
                subprocess.run(command(args,'point',step=step),check=True,stdout=log,stderr=subprocess.STDOUT)
        summarize(args)
        stage.store(args.workdir/'supervisor_status.json',dict(phase='complete',updated_utc=datetime.now(timezone.utc).isoformat()),root=args.workdir)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('run','train','probe','point','summarize'))
    p.add_argument('--workdir',type=Path,default=Path.cwd()/'p02_grpo_from_sft500')
    p.add_argument('--source-root',type=Path,default=Path.cwd()/'p02_fulltrain_3232')
    p.add_argument('--course-code',type=Path,default=Path.cwd()/'p02_fulltrain_code_3232_v3')
    p.add_argument('--old-trend',type=Path,default=Path.cwd()/'p02_sft_checkpoint_trend')
    p.add_argument('--prior-root',type=Path,default=Path.cwd()/'p02_stage_comparison_full')
    p.add_argument('--inputs-path',type=Path,default=HERE/'p02_grpo_from_sft500_inputs.json')
    p.add_argument('--cohort-path',type=Path,default=HERE/'p02_sft_trend_cohort.json')
    p.add_argument('--step',type=int,choices=STEPS);p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    for name in ('workdir','source_root','course_code','old_trend','prior_root','inputs_path','cohort_path'):
        setattr(args,name,getattr(args,name).resolve())
    args.inputs=read_json(args.inputs_path);args.cohort=read_json(args.cohort_path)
    args.template=args.course_code/'P02_Enhancing_Reasoning_Capability_in_LLMs_student.ipynb'
    args.prompt=args.course_code/'p02_five_rules_system_prompt.txt'
    stage.validate_workdir(args.workdir,args.source_root,args.course_code,args.old_trend,args.prior_root,HERE)
    validate_inputs(args)
    args.workdir.mkdir(parents=True,exist_ok=True);stage.validate_stage_paths(args.workdir)
    if args.action=='point':
        require(args.step is not None,'A checkpoint step is required.');point(args,args.step)
    else:globals()[args.action](args)


if __name__=='__main__':main()
