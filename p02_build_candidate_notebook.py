"""Assemble a disabled, unexecuted candidate using verified course-era sources."""
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from pprint import pformat


ROOT = Path(__file__).resolve().parent
COURSE = ROOT / 'p02_results/fulltrain_3232_final/evidence/p02_fulltrain_code_3232_v3'
REWARD = ROOT / 'p02_results/grpo_from_sft500_final/evidence/p02_grpo_from_sft500_code_v1'
GRPO = ROOT / 'p02_results/grpo_from_sft500_final/evidence/p02_grpo_from_sft500'
DEST = ROOT / 'p02_results/final_candidate_readiness/P02_existing_grpo_candidate_DRAFT.ipynb'

INPUTS = {
    COURSE / 'P02_Enhancing_Reasoning_Capability_in_LLMs_student.ipynb': '710576d05fe7ed15f10261c270448b534e6251f5adb99dab548a938fb2c19898',
    COURSE / 'p02_fulltrain_3232.py': 'b9f5ebb2d77132564468ee015d2a070ce7e77a9ed9a304223af3b21a17210139',
    COURSE / 'p02_fulltrain_tools/p02_recipe_v3.py': '904d656129fb4b8e59ef3541e3cb7e9fcef49fbde50e919bfad8413d7c240904',
    COURSE / 'p02_five_rules_system_prompt.txt': 'fc78f39ec0c0af4ae224a4be98ff10dbad8bae9e444ccb73aa8c0a7ac94fd7a2',
    COURSE / 'p02_reference_overrides.json': '65736f2f6864727a86b21314b0633ee7c71e6d6fa0a2f6bbe63c7500e3d5c5bc',
    REWARD / 'p02_reference_reward.py': 'a8935e864b3631031c4768f01284214aa52d53bda77538b3f34b48e5f345deb7',
    REWARD / 'p02_tiered_reward.py': 'dc5efad69e3d05b82c94bfd47f5941a93d6fd772aff941a5e6c6bb54af1373fc',
    GRPO / 'recipe.json': '31a72d30e0b3dc4357bca9207552f6a15f51a2ae48f8ed5c9473feda860a6f9f',
}


def verified(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != INPUTS[path]:
        raise ValueError(f'Verified source changed: {path.name}')
    return raw.decode('utf-8-sig')


def definitions(text, names):
    selected = []
    for node in ast.parse(text).body:
        keys = ([node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                [t.id for t in node.targets if isinstance(t, ast.Name)]
                if isinstance(node, ast.Assign) else [])
        if set(keys) & set(names):
            selected.append(ast.get_source_segment(text, node))
    return '\n\n'.join(selected)


TRAINING = '''# Explicitly select rebuild or verified reuse only after this draft is frozen.
class StopAtSelectedStep(TrainerCallback):
    def __init__(self, stop_step):
        self.stop_step = stop_step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_step:
            control.should_training_stop = True
            control.should_save = True


def file_sha256(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


mode = recipe_dic["execution_config"]["training_mode"]
if mode == "rebuild":
    data = Dataset.from_list([
        {k: row[k] for k in ("input_ids", "attention_mask", "labels")}
        for row in prepared_training_rows
    ])
    sft_trainer = SFTTrainer(
        model=model, processing_class=tokenizer,
        args=SFTConfig(**recipe_dic["sft_config"]), train_dataset=data,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, pad_to_multiple_of=8),
        callbacks=[CSVLoggingCallback(os.path.join(output_dir, "sft_training_stats.csv")),
                   StopAtSelectedStep(recipe_dic["selection_config"]["sft_step"])],
    )
    sft_trainer.train()
    if sft_trainer.state.global_step != recipe_dic["selection_config"]["sft_step"]:
        raise ValueError("SFT did not stop at its selected prefix.")
    sft_source = Path(recipe_dic["sft_config"]["output_dir"]) / "checkpoint-500" / "adapter_model.safetensors"
    recipe_dic["execution_config"]["actual_sft_source_sha256"] = file_sha256(sft_source)
    del sft_trainer
    gc.collect()
    torch.cuda.empty_cache()

    training_args = GRPOConfig(**recipe_dic["grpo_config"])
    trainer = GRPOTrainer(
        model=model, processing_class=tokenizer, args=training_args,
        reward_funcs=[format_reward, correctness_reward, equation_reward],
        train_dataset=train_dataset,
        callbacks=[CSVLoggingCallback(training_log_path),
                   StopAtSelectedStep(recipe_dic["selection_config"]["grpo_step"])],
    )
    trainer.train()
    if trainer.state.global_step != recipe_dic["selection_config"]["grpo_step"]:
        raise ValueError("GRPO did not stop at its selected prefix.")
    final_source = Path(training_args.output_dir) / "checkpoint-1400" / "adapter_model.safetensors"
    recipe_dic["execution_config"].update(
        training_performed_in_this_notebook=True,
        actual_grpo_source_sha256=file_sha256(final_source),
    )
elif mode == "reuse_verified":
    course_project = Path(sys.prefix).parent
    source = course_project / "p02_grpo_from_sft500/grpo/lora_nodes/step_1400"
    expected_sha = "30abfcf0ff1bdb2c349887cb419193eb6146167441fd4887546098cdc6c40906"
    if file_sha256(source / "adapter_model.safetensors") != expected_sha:
        raise ValueError("The verified existing GRPO source is absent or changed.")
    saved = load_file(str(source / "adapter_model.safetensors"), device="cpu")
    current = get_peft_model_state_dict(model)
    if current.keys() != saved.keys() or len(saved) != 392:
        raise ValueError("Existing adapter keys differ from the loaded model.")
    restored = set_peft_model_state_dict(model, saved)
    if restored.unexpected_keys or any(".lora_" in k for k in restored.missing_keys):
        raise ValueError("Existing adapter restoration was incomplete.")
    current = get_peft_model_state_dict(model)
    if not all(torch.equal(current[k].cpu(), v.to(current[k].dtype)) for k, v in saved.items()):
        raise ValueError("Existing source values were changed during restoration.")
    history = [
        ("training_stats_20261129T135626445852Z.csv", "e1a3d31c0c750d71709539f2df4d7fe274b6219956143bfae720db833c7f4dcf"),
        ("training_stats_20261130T062709174358Z.csv", "cd1a90d974330c2e7a9c4c5296410ff30787dde734af0a932590b4f70e7e5595"),
    ]
    historical_rows = []
    for filename, expected in history:
        path = course_project / "p02_grpo_from_sft500/grpo" / filename
        if file_sha256(path) != expected:
            raise ValueError("A historical training CSV is absent or changed.")
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            historical_rows.extend(reader)
    metric_rows = [r for r in historical_rows if r["loss"]]
    if [int(r["step"]) for r in metric_rows] != list(range(5, 2001, 5)):
        raise ValueError("Historical GRPO log segments do not form the full training trace.")
    with open(training_log_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(historical_rows)
    recipe_dic["execution_config"].update(
        training_performed_in_this_notebook=False, actual_grpo_source_sha256=expected_sha,
        reused_log_includes_later_unselected_steps=True,
    )
    print("Reused verified prior training. No new training was performed in this execution.")
else:
    raise ValueError("Unknown explicit training mode.")

lora_dir = os.path.join(output_dir, "grpo_saved_lora")
model.save_lora(lora_dir)
print("Saved the candidate with model.save_lora:", lora_dir)
FastLanguageModel.for_inference(model)
'''


def build_notebook():
    texts = {path: verified(path) for path in INPUTS}
    template = COURSE / 'P02_Enhancing_Reasoning_Capability_in_LLMs_student.ipynb'
    nb = deepcopy(json.loads(texts[template]))
    cells = {cell['id']: cell for cell in nb['cells']}

    def set_source(identity, text):
        cells[identity]['source'] = (text.strip() + '\n').splitlines(keepends=True)

    imports = ''.join(cells['80f395f0']['source']) + '''
import ast
import gc
import sys
from fractions import Fraction
from hashlib import sha256
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
'''
    set_source('80f395f0', imports)
    recipe = json.loads(texts[GRPO / 'recipe.json'])
    recipe['historical_reference'] = dict(
        sft_source_sha256=recipe['source_checkpoint']['source_sha256'],
        grpo_source_sha256='30abfcf0ff1bdb2c349887cb419193eb6146167441fd4887546098cdc6c40906',
        note='Verified historical lineage; rebuilt weight identities are recorded separately.',
    )
    for key in ('source_checkpoint', 'experiment_config'):
        recipe.pop(key, None)
    recipe['model_config']['max_seq_length'] = 1280
    recipe['sft_config'].update(max_steps=3000, output_dir='grpo_output/sft_checkpoints')
    recipe['grpo_config']['output_dir'] = 'grpo_output/checkpoints'
    recipe['eval_config'].update(num_rounds=4, eval_model='both', eval_target=None)
    recipe['sampling_params'] = dict(n=9, temperature=.9, top_p=.95, max_tokens=512)
    recipe['selection_config'] = dict(sft_step=500, grpo_step=1400, frozen=False)
    recipe['historical_training_model_context'] = 1152
    recipe['execution_config'] = dict(training_mode='rebuild', training_performed_in_this_notebook=False)
    set_source('7889e8ee', 'CANDIDATE_EXECUTION_ENABLED = False\nrecipe_dic = ' + pformat(recipe, sort_dicts=False, width=100) + '''
recipe_dic["model_config"]["model"] = model_name
recipe_dic["identity_config"]["student_id"] = STUDENT_ID
recipe_dic["sft_config"]["output_dir"] = os.path.join(output_dir, "sft_checkpoints")
recipe_dic["grpo_config"]["output_dir"] = os.path.join(output_dir, "checkpoints")
recipe_dic["execution_config"]["training_mode"] = os.environ.get("P02_CANDIDATE_TRAINING_MODE", "rebuild")
if recipe_dic["execution_config"]["training_mode"] not in ("rebuild", "reuse_verified"):
    raise ValueError("Unknown candidate execution mode; choose rebuild or reuse_verified.")
''')
    guard = '''if not CANDIDATE_EXECUTION_ENABLED or not recipe_dic["selection_config"]["frozen"]:
    raise RuntimeError("Unexecuted candidate draft: freeze the selection and explicitly enable execution first.")
'''
    set_source('1476af35', guard + '\n' + ''.join(cells['1476af35']['source']))
    prompt = texts[COURSE / 'p02_five_rules_system_prompt.txt'].strip()
    set_source('9860d3ae', 'system_prompt = ' + repr(prompt))
    recipe_tree = ast.parse(texts[COURSE / 'p02_fulltrain_tools/p02_recipe_v3.py'])
    equations = next(ast.literal_eval(node.value) for node in recipe_tree.body
                     if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'EQUATIONS' for t in node.targets))
    reward_source = '\n\n'.join([
        ''.join(cells['e03ea7cd']['source']),
        definitions(equations, ('literal_pattern', 'checked_equation')),
        definitions(texts[REWARD / 'p02_reference_reward.py'], ('BRACKETS', 'ANNOTATIONS', 'GROUPED_NUMBER', '_remove_separators', 'equation_key')),
        definitions(texts[REWARD / 'p02_tiered_reward.py'], ('reference_intermediates', 'tiered_equation_reward')),
        '''def equation_reward(completions, answer, worked_solution, **kwargs):
    return tiered_equation_reward(completions, answer, worked_solution,
        correctness=correctness_reward, shape=exact_structure, check=checked_equation)''',
    ])
    set_source('e03ea7cd', reward_source)
    helpers = definitions(texts[COURSE / 'p02_fulltrain_3232.py'], ('prompt_for', 'encode_example'))
    helpers += '\n\n' + definitions(equations, ('reference_rationale',))
    helpers = helpers.replace("    return {'input_ids': full", '''    if len(full) > recipe_dic["sft_config"]["max_length"]:
        raise ValueError("A complete supervised sequence exceeds 1152 tokens; no truncation is allowed.")
    return {'input_ids': full''')
    overrides = json.loads(texts[COURSE / 'p02_reference_overrides.json'])
    data = 'DEMO_IDS = (5870, 4724, 4666)\nREFERENCE_OVERRIDES = ' + pformat(overrides, width=100) + '\n\n' + helpers + '''


def verify_training_split(rows):
    if len(rows) != 7473:
        raise ValueError("The official training split size changed.")
    identity = sha256(json.dumps([
        {"question": row["question"], "answer": row["answer"]} for row in rows
    ], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if identity != recipe_dic["dataset_config"]["data_sha256"]:
        raise ValueError("The official training split fingerprint changed.")


gsm8k = load_dataset("openai/gsm8k", "main")
if len(gsm8k["train"]) != 7473 or len(gsm8k["test"]) != 1319:
    raise ValueError("The supplied official GSM8K split sizes changed.")
verify_training_split(gsm8k["train"])
if [extract_hash_answer(gsm8k["train"][i]["answer"]) for i in DEMO_IDS] != ["420", "12", "25"]:
    raise ValueError("Training demonstration source labels changed.")
prepared_training_rows = []
for source_id, row in enumerate(gsm8k["train"]):
    gold = extract_hash_answer(row["answer"])
    rationale = REFERENCE_OVERRIDES.get(str(source_id), {}).get("rationale", reference_rationale(row["answer"]))
    messages = [{"role": "system", "content": prompt_for(source_id, system_prompt)},
                {"role": "user", "content": row["question"]}]
    response = f"<think>{rationale}</think>\\n<answer>{gold}</answer>"
    encoded = encode_example(tokenizer, messages, response)
    prepared_training_rows.append(dict(source_id=source_id, prompt=messages, answer=gold,
        worked_solution=response, **encoded))
ids = list(range(7473)) + [0, 1, 2]
train_dataset = Dataset.from_list([
    {key: prepared_training_rows[i][key] for key in ("source_id", "prompt", "answer", "worked_solution")}
    for i in ids
])
print("Prepared all 7473 official training sources; GRPO catalog padded to", len(train_dataset))
'''
    set_source('167df621', data)
    set_source('1296b5b3', TRAINING)
    cells['0a97488c']['source'] = (''.join(cells['0a97488c']['source']) + '\n\n'
        '**Candidate preparation status:** This is an unexecuted draft for the existing SFT500 → GRPO1400 candidate. '
        'Its selection is not frozen and execution is disabled before model loading. It is not a submission-ready notebook.\n').splitlines(keepends=True)
    set_source('ed03dec2', '''The candidate combines a training-only prompt with three demonstrations, assistant-only supervised fine-tuning, LoRA and classical group-normalized GRPO. SFT checkpoint500 comes from a 3000-update cosine schedule; GRPO checkpoint1400 comes from a 2000-update schedule. The correctness, format and arithmetic rewards contribute at most2.0,0.5 and0.25. Wrong answers may receive only0.10 arithmetic credit for a verified reference intermediate. Demonstrations are excluded from their own training source prompts.

The allocation context is1280 for512-token evaluation, while supervised examples are limited to1152 and GRPO uses704 prompt/320 completion tokens. Historical training allocated1152 tokens; changing the allocation limit does not change those input/output training budgets. A rebuilt trajectory is a new run, not a claim of bitwise-identical historical weights. The default execution mode rebuilds the complete training pipeline without external checkpoint files. Only the explicit environment setting P02_CANDIDATE_TRAINING_MODE=reuse_verified selects prior weights; their source and training CSV hashes are checked and reuse is disclosed in the saved recipe. Missing or changed prior artifacts raise an error rather than starting unrequested training.

The table below measures the joint base-to-adapter difference under the same prompt and inference policy. It cannot separately attribute gains to SFT, GRPO, either reward, demonstrations or voting. The following first-sample comparison isolates answer selection only on the existing sampled outputs.

For an ablation study, I would reserve a grouped training-side validation set before tuning, then compare SFT-only against SFT+GRPO from the same source, remove arithmetic reward in another run, and remove reasoning guidance/demonstrations in a matched run. I would hold update and generation budgets fixed and repeat paired seeds. Contributions can interact and need not add. The400 official-test questions used during development are disclosed as development data, not an independent holdout. The final full four-round evaluation measures sampling variation, not training-seed reproducibility.''')
    set_source('871a4b76', '''The plot uses the actual GRPO CSV for this execution mode. For verified reuse it includes the original full2000-update log; the vertical line marks selected checkpoint1400, and later updates are not part of that selected adapter. A fresh rebuild stops at1400 while retaining the2000-update learning-rate horizon. Training reward and policy loss describe optimization on training rollouts and cannot alone prove better generalization.''')
    chart = ''.join(cells['p02-training-chart']['source']).replace('plt.show()', '''for axis in axes:
    axis.axvline(recipe_dic["selection_config"]["grpo_step"], color="gray", linestyle="--", linewidth=1)
plt.show()''')
    set_source('p02-training-chart', chart)
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            cell.update(execution_count=None, outputs=[])
    nb['metadata']['p02_candidate_draft'] = dict(executed=False, final_selection_frozen=False, automatic_training=False)
    return nb


def main():
    nb = build_notebook()
    DEST.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    if DEST.exists() and DEST.read_text(encoding='utf-8') != text:
        raise ValueError('A different draft exists; review it rather than overwrite it.')
    DEST.write_text(text, encoding='utf-8')
    manifest = dict(kind='unexecuted-disabled-candidate-draft', final_selection_frozen=False,
        executed=False, new_gpu_work=False, source_files={str(p.relative_to(ROOT)): h for p, h in INPUTS.items()},
        notebook_sha256=sha256(DEST.read_bytes()).hexdigest(), builder_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    DEST.with_name('candidate_draft_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(path=str(DEST), sha256=manifest['notebook_sha256'], executed=False)))


if __name__ == '__main__':
    main()
