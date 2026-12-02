"""One fixed400 inference run:31 raw answers, matched9/15/21/31 vote prefixes."""
import argparse
from contextlib import ExitStack,chdir
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import p02_temperature_sweep as base
import p02_old_best_baseline_512 as baseline

g=base.g
COUNTS=(9,15,21,31)
N=31
WORK='p02_vote_scaling_1400_t05'


def validate_cache(cached,identity,index,reference,extractor):
    base.require(cached['identity']==identity,'Different model/prompt/vote/sampling cache identity.')
    row=cached['result']
    base.require(row['official_test_index']==index and row['request_seed']==3407+1000*index
        and row['question']==reference['question'] and row['expected']==reference['expected'],
        'Cached question/index/seed/gold differs.')
    if 'error_message' in row:
        base.require(row['response'] is None and isinstance(row['error_message'],str),'Invalid failed attempt.')
    else:
        base.require(isinstance(row['response'],list) and len(row['response'])==N
            and all(isinstance(s,str) for s in row['response']),'Exactly31 raw strings are required.')
        meta=row['generation_metadata']
        base.require(len(meta)==N and all(type(m['tokens']) is int and 0<=m['tokens']<=512 for m in meta),
            'Invalid generation count/token metadata.')
        vote,(hit,_,fmt)=g.trend.score([extractor(s) for s in row['response']],row['expected'])
        base.require((row['predicted'],row['correct'],row['has_format'])==(vote,hit,fmt),
            'Raw answers disagree with cached vote/format.')
    return row


def prefix_summaries(rows,extractor):
    result={}
    for count in COUNTS:
        selected=[]
        for row in rows:
            item=dict(row)
            if 'error_message' not in row:
                base.require(len(row['response'])==N,'Incomplete31-answer pool.')
                item['response']=row['response'][:count]
                item['generation_metadata']=row['generation_metadata'][:count]
            selected.append(item)
        result[str(count)]=base.metrics(selected,extractor)
    return result


def prepare(project):
    project=project.resolve();work=project/WORK
    base.require(project.name=='reasoning-and-agents-education','Use the existing course project.')
    o=base.original_args(project);g.validate_inputs(o)
    base.require(g.stage.digest(Path(base.__file__))==baseline.BASE_SHA
        and g.stage.digest(Path(g.__file__))==base.ORIGINAL_CODE_SHA,'Frozen helpers changed.')
    source=o.workdir/'grpo/lora_nodes/step_1400/adapter_model.safetensors'
    native=project/'p02_old_best_baseline_512/inference/final'
    base.require(g.stage.digest(source)==base.SOURCE_SHA,'Wrong existing SFT500/GRPO1400 source.')
    base.require(g.stage.digest(native/'adapter_model.safetensors')==base.NATIVE_SHA
        and g.stage.digest(native/'adapter_config.json')==baseline.NATIVE_CONFIG_SHA,'Wrong native adapter.')
    g.verify_adapter_config(native)
    refs=g.read_json(project/'p02_old_best_baseline_512/references.json')
    base.require(sha256(json.dumps(refs,sort_keys=True).encode()).hexdigest()==
        'fb4927b8a65f53b56d2f0b3cdf1dccb781dfe71aa0abee6fb9a3fff6a8a402e1','Reference set changed.')
    ids=o.cohort['original_test_indices']
    base.require(len(ids)==400 and len(set(ids))==400 and all(type(i) is int and 0<=i<1319 for i in ids),
        'Wrong fixed400 development cohort.')
    prompt=o.prompt.read_text(encoding='utf-8-sig').strip()
    sampling=dict(n=N,temperature=.5,top_p=.95,max_tokens=512)
    protocol=dict(kind='vote_count_scaling_old_grpo1400_t05',runner_sha256=g.stage.digest(Path(__file__)),
        source_sha256=base.SOURCE_SHA,native_sha256=base.NATIVE_SHA,native_config_sha256=baseline.NATIVE_CONFIG_SHA,
        prompt_sha256=g.stage.digest(o.prompt),template_sha256=g.stage.digest(o.template),
        cohort_file_sha256=g.stage.digest(o.cohort_path),original_indices=ids,
        references_sha256=sha256(json.dumps(refs,sort_keys=True).encode()).hexdigest(),
        sampling=sampling,counts=list(COUNTS),max_seq_length=1280,rounds=1,questions=400,
        seed_rule='3407+1000*original_official_test_index',additional_training_steps=0,
        independent_holdout=False,baseline='New31-answer pool first9; prior9 output is historical only.')
    g.stage.validate_workdir(work,o.workdir,o.course_code,project/'p02_old_best_baseline_512',
        project/'p02_fresh_augmented_sft_v1')
    work.mkdir(parents=True,exist_ok=True);g.stage.validate_stage_paths(work)
    base.require(shutil.disk_usage(work).free>=512*1024**2,'Insufficient space for raw outputs.')
    base.pin(work/'protocol.json',protocol,work)
    base.pin(work/'references.json',{str(i):refs[i] for i in ids},work)
    cfg=deepcopy(g.read_json(project/'p02_old_best_baseline_512/recipe.json'))
    cfg['sampling_params']=sampling
    cfg['dataset_config']['eval_size']=400
    cfg['experiment_config']=dict(kind=protocol['kind'],protocol=protocol,training_performed=False)
    base.pin(work/'recipe.json',cfg,work)
    return SimpleNamespace(project=project,workdir=work,o=o,refs=refs,ids=ids,prompt=prompt,
        native=native,protocol=protocol,cfg=cfg)


def replay(c):
    extractor=g.load_extractor(c.o.template);identity=baseline.cache_identity(c.protocol)
    cache=c.workdir/'raw_cache'
    base.require({p.name for p in cache.glob('*.json')}=={f'{3407+1000*i}.json' for i in c.ids},
        'A complete fixed400 cache is required.')
    rows=[validate_cache(g.read_json(cache/f'{3407+1000*i}.json'),identity,i,c.refs[i],extractor) for i in c.ids]
    summaries=prefix_summaries(rows,extractor)
    return rows,summaries


def evaluate(c):
    cache=c.workdir/'raw_cache';cache.mkdir(exist_ok=True)
    extractor=g.load_extractor(c.o.template);identity=baseline.cache_identity(c.protocol)
    expected={f'{3407+1000*i}.json':i for i in c.ids}
    for p in cache.glob('*.json'):
        base.require(p.name in expected,'Unexpected cached question.')
        i=expected[p.name];validate_cache(g.read_json(p),identity,i,c.refs[i],extractor)
    if len(list(cache.glob('*.json')))==400:return
    before=g.trend.gpu_preflight();g.stage.store(c.workdir/'gpu_before_load.json',before,root=c.workdir)
    core=g.load_core(c.o)
    base.status(c,phase='loading_model',completed=len(list(cache.glob('*.json'))),total=400,n=N)
    with chdir(c.workdir):
        ns=core.course_namespace(c.o.template,model=True,total=1280)
        model,tokenizer,torch=ns['model'],ns['tokenizer'],ns['torch']
        base.require(next(p for n,p in model.named_parameters() if '.lora_' not in n).dtype==torch.bfloat16,
            'Expected the unchanged BF16 backbone.')
        ns['FastLanguageModel'].for_inference(model)
        ns['recipe_dic']=c.cfg
        exec(compile(base.solver_with_metadata(''.join(g.read_json(c.o.template)['cells'][64]['source'])),
            '<student solver with raw generation metadata>','exec'),ns)
        test=ns['load_dataset']('openai/gsm8k','main',split='test')
        base.require(len(test)==1319 and all(test[i]['question']==c.refs[i]['question']
            and ns['extract_hash_answer'](test[i]['answer'])==c.refs[i]['expected'] for i in c.ids),
            'Official test identity changed.')
        lengths={i:len(tokenizer.apply_chat_template([dict(role='system',content=c.prompt),
            dict(role='user',content=c.refs[i]['question'])],tokenize=True,add_generation_prompt=True)) for i in c.ids}
        base.require(max(lengths.values())+512<=1280,'Input truncation is prohibited.')
        base.pin(c.workdir/'input_lengths.json',lengths,c.workdir)
        base.require(g.stage.digest(c.native/'adapter_model.safetensors')==base.NATIVE_SHA,
            'Native weights changed before loading.')
        with g.stage.MemoryMonitor(torch,c.workdir/'eval_memory.json'):
            request=model.load_lora(str(c.native));started=time.monotonic()
            for i in c.ids:
                path=cache/f'{3407+1000*i}.json'
                if not path.exists():
                    begin=time.monotonic()
                    row=ns['solve_single_problem'](test[i],c.prompt,model,c.cfg['sampling_params'],request,
                        request_seed=3407+1000*i)
                    row.update(official_test_index=i,elapsed_seconds=time.monotonic()-begin)
                    payload=dict(identity=identity,result=row)
                    validate_cache(payload,identity,i,c.refs[i],extractor)
                    g.stage.store(path,payload,root=c.workdir)
                    if 'error_message' in row:
                        base.require(len(list(cache.glob('*.json')))>1,
                            'First31-answer sanity request failed; original attempt retained.')
                base.status(c,phase='evaluating',completed=len(list(cache.glob('*.json'))),total=400,n=N,
                    counts=list(COUNTS),temperature=.5,elapsed_this_process_seconds=time.monotonic()-started)


def run(project):
    c=prepare(project)
    with ExitStack() as locks:
        # Same ordering as existing generation workers; the current SFT queue is terminal.
        for path in (c.workdir/'supervisor.lock',c.workdir/'generation.lock',
            project/'p02_old_best_baseline_512/generation.lock',c.o.workdir/'generation.lock',
            c.o.old_trend/'generation.lock',c.o.prior_root/'generation.lock',
            project/'p02_fresh_augmented_sft_v1/continuation/supervisor.lock'):
            locks.enter_context(g.stage.exclusive_lock(path))
        try:
            evaluate(c)
            rows,summaries=replay(c)
            memory=g.memory_evidence(c.workdir,'eval')
            block=dict(protocol=c.protocol,summaries=summaries,results=rows,memory=memory,
                measured_request_seconds=sum(r.get('elapsed_seconds',0) for r in rows),
                new_generations=sum(len(r['response']) for r in rows if 'error_message' not in r))
            base.pin(c.workdir/'results.json',block,c.workdir)
            base.pin(c.workdir/'complete.json',dict(success=True,questions=400,n=N,counts=list(COUNTS),
                temperature=.5,rounds=1,training_performed=False),c.workdir)
            base.status(c,phase='complete',completed=400,total=400,summaries=summaries)
        except Exception as error:
            base.status(c,phase='attention_required',error_type=type(error).__name__,error=str(error))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','verify'))
    parser.add_argument('--project',type=Path,default=Path.cwd())
    args=parser.parse_args();project=args.project.resolve()
    if args.action=='run':run(project)
    else:
        c=prepare(project)
        if args.action=='verify':print(json.dumps(replay(c)[1],indent=2))
        else:print(json.dumps(c.protocol,indent=2))
