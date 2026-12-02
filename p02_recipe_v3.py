"""Stage v3 beside the EBU6505 course repo without starting model training.

From the repo root (containing the prepared P02 student notebook):
    python p02_recipe_v3.py
    uv run --frozen python p02_tools_v3/p02_candidate.py diagnose
    uv run --frozen python p02_tools_v3/p02_candidate.py train
    uv run --frozen python p02_tools_v3/p02_candidate.py screen --samples 9 --temperature 0.5
    uv run --frozen python p02_tools_v3/p02_candidate.py confirm --samples 5 --temperature 0.5
    uv run --frozen python p02_tools_v3/p02_finalize.py --samples 5 --temperature 0.5

The last two commands illustrate a choice made after screening. Use the selected
width and temperature for both confirmation and finalization.
"""

import argparse
from pathlib import Path
import tarfile
import tempfile


DEMOS = (
    (1314, "A train travels 270 miles in 3 hours. At the same rate, how many additional hours "
           "would it take to travel an additional 180 miles?", "2",
     "[270 / 3 = 90] miles per hour. [180 / 90 = 2] hours.",
     ("270/3=90", "180/90=2")),
    (2984, "Joshua packs 12 bottles in each crate. He has a total of 130 bottles and 10 crates. "
           "How many bottles will not be placed in a crate?", "10",
     "[12 * 10 = 120] bottles fit. [130 - 120 = 10] bottles remain.",
     ("12*10=120", "130-120=10")),
)


def prompt_source():
    return ("# Demonstrations use verified questions from the fitting split.\n"
            f"demo_rows = {DEMOS!r}\n"
            'system_prompt = (\n'
            '    "Solve the word problem. Show each necessary calculation with units. "\n'
            '    "Write arithmetic as [expression = result]. Return only "\n'
            '    f"{reasoning_start}working{reasoning_end} and {solution_start}number{solution_end}."\n'
            ')\nfor _, demo_question, demo_answer, demo_work, _ in demo_rows:\n'
            '    system_prompt += (f"\\nQ: {demo_question}\\n"\n'
            '                      f"{reasoning_start}{demo_work}{reasoning_end}"\n'
            '                      f"{solution_start}{demo_answer}{solution_end}")')


SPLIT = r'''
# The original seeded question-level splits are carried forward unchanged.
split_cfg = recipe_dic["dataset_config"]
raw_train = gsm8k["train"]
question_keys = [" ".join(q.casefold().split()) for q in raw_train["question"]]
first_row = {}
for idx, key in enumerate(question_keys):
    first_row.setdefault(key, idx)
ordered_keys = list(first_row)
random.Random(split_cfg["split_seed"]).shuffle(ordered_keys)
dev_ids = {
    "screen": [first_row[k] for k in ordered_keys[:128]],
    "previous_confirm": [first_row[k] for k in ordered_keys[128:512]],
    "v2_confirm": [first_row[k] for k in ordered_keys[512:896]],
}
old_keys = set(ordered_keys[:896])
for idx, question, answer, _, equations in demo_rows:
    row = raw_train[idx]
    reference_equations = re.findall(r"<<([^<>]+)>>", row["answer"])
    if (row["question"] != question or extract_hash_answer(row["answer"]) != answer
            or tuple(reference_equations) != equations or question_keys[idx] in old_keys):
        raise ValueError(f"Training demonstration {idx} differs from its verified source.")


def operation_family(row):
    # An operational proxy for related meanings: target units, operator sequence,
    # and whether an annotated calculation reuses an earlier intermediate value.
    ask = re.split(r"[.?!]\s+", row["question"].lower().strip())[-1]
    units = (
        ("money", r"\b(dollars?|cost|price|money|paid|pay|profit|earn|spend|spent|change)\b"),
        ("time", r"\b(hours?|minutes?|seconds?|days?|weeks?|years?|time|old|age)\b"),
        ("distance", r"\b(miles?|meters?|feet|inches?|distance|length|kilometers?)\b"),
        ("fraction", r"\b(percent|percentage|fraction|proportion|ratio)\b"),
        ("mass", r"\b(pounds?|kilograms?|grams?|ounces?|weight)\b"),
        ("volume", r"\b(liters?|gallons?|cups?|volume)\b"),
    )
    target = next((name for name, pattern in units if re.search(pattern, ask)), "count")
    prior = []
    steps = []
    for equation in re.findall(r"<<([^<>]+)>>", row["answer"]):
        lhs, sep, rhs = equation.replace(",", "").rpartition("=")
        if sep:
            numbers = re.findall(r"\d+(?:\.\d+)?|\.\d+", lhs)
            refs = tuple(max((j + 1 for j, val in enumerate(prior) if val == n), default=0) for n in numbers)
            operations = "".join(re.findall(r"[+*/%-]", lhs))
            steps.append((operations, refs))
            prior.append(rhs.strip())
    return (target, tuple(steps)), min(5, max(2, len(steps)))


families, tiers = zip(*(operation_family(row) for row in raw_train))
excluded_families = {families[first_row[k]] for k in old_keys}
demo_families = {families[row[0]] for row in demo_rows}
groups = {}
for key in ordered_keys[896:]:
    i = first_row[key]
    family = families[i]
    if family not in excluded_families and family not in demo_families:
        groups.setdefault(family, []).append(i)

# Reserve 96 per operation-count tier (<=2, 3, 4, >=5). Whole families
# are excluded from fitting, including overflow rows at a quota boundary.
reserved_families = set()
fresh = []
for tier in (2, 3, 4, 5):
    available = [(family, ids) for family, ids in groups.items() if tiers[ids[0]] == tier]
    rng = random.Random(split_cfg["split_seed"] + tier)
    rng.shuffle(available)
    taken = 0
    for family, ids in available:
        reserved_families.add(family)
        # Limit representation by any single template in the reported sample.
        subset = ids[:min(8, 96 - taken)]
        fresh.extend(subset)
        taken += len(subset)
        if taken == 96:
            break
    if taken != 96:
        raise ValueError(f"Not enough unseen operation families for tier {tier}: {taken}.")
dev_ids["confirm"] = fresh
held_keys = old_keys | {q for q, family in zip(question_keys, families) if family in reserved_families}
train_ids = [i for i, key in enumerate(question_keys) if key not in held_keys]
if not all(row[0] in train_ids for row in demo_rows):
    raise ValueError("Both fixed demonstrations must be fitting rows.")
if {families[i] for i in train_ids}.intersection(reserved_families):
    raise ValueError("A confirmation calculation family entered the fitting split.")
train_dataset = train_dataset.select(train_ids)
split_cfg.update(train_size=len(train_dataset), confirm_family_count=len(reserved_families),
                 family_guard_rows=len(raw_train) - len(train_ids) - 896 - len(fresh),
                 demonstration_train_rows=[row[0] for row in demo_rows])
print(f"Fitting rows: {len(train_ids)}. Fresh family-disjoint confirmation: {len(fresh)}. "
      f"Extra excluded family rows: {split_cfg['family_guard_rows']}.")
'''


EQUATIONS = r'''
# Only a bounded arithmetic grammar is recognized. Fractions compare exact
# decimal values without executing generated text or approximating with floats.
literal_pattern = r"(?:[0-9]{1,9}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})"


def checked_equation(text):
    if len(text) > 80:
        return None
    left_text, sep, stated = text.partition("=")
    stated = re.sub(r"^([+-])\s+", r"\1", stated.strip())
    if not sep or not re.fullmatch(rf"[+-]?{literal_pattern}", stated):
        return None
    # Each number and operator is consumed by a small precedence parser. No
    # Python expressions, names, exponentiation or function calls are supported.
    tokens = re.findall(literal_pattern + r"|[()+*/-]", left_text)
    if (not tokens or len(tokens) > 23
            or "".join(tokens) != re.sub(r"\s+", "", left_text)):
        return None
    pos = 0

    def atom():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError
        token = tokens[pos]
        pos += 1
        if token in ("-", "+"):
            value = atom()
            return -value if token == "-" else value
        if token == "(":
            value = expression(0)
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError
            pos += 1
            return value
        if not re.fullmatch(literal_pattern, token):
            raise ValueError
        return Fraction(token)

    precedence = {"+": 1, "-": 1, "*": 2, "/": 2}
    def expression(minimum):
        nonlocal pos
        value = atom()
        while pos < len(tokens) and precedence.get(tokens[pos], -1) >= minimum:
            op = tokens[pos]
            pos += 1
            right = expression(precedence[op] + 1)
            if op == "+":
                value += right
            elif op == "-":
                value -= right
            elif op == "*":
                value *= right
            else:
                value /= right
            if max(abs(value.numerator), value.denominator) > 10**15:
                raise ValueError
        return value

    try:
        result = expression(0)
    except (ValueError, ZeroDivisionError):
        return None
    if pos != len(tokens):
        return None
    claimed = Fraction(stated)
    return claimed if result == claimed else None


def reference_rationale(answer):
    lines = []
    for line in answer.split("####", 1)[0].strip().splitlines():
        # Preserve the explanation and write every annotated calculation explicitly.
        prose = re.sub(r"<<[^<>]*>>", "", line).strip()
        for eq in dict.fromkeys(re.findall(r"<<([^<>]+)>>", line)):
            tokens = re.findall(r"(?:\d+(?:\.\d+)?|\.\d+)|[+*/%=()-]", eq.replace(",", ""))
            if "".join(tokens) != re.sub(r"[\s,]", "", eq):
                continue
            printed = "[" + " ".join(tokens) + "]"
            display = r"\s*[$£]?\s*".join(re.escape(t) if t != "*" else r"(?:\*|x|×)" for t in tokens)
            # Replace an already-written calculation once. Otherwise append the
            # annotation, e.g. when the source gives only the result in prose.
            prose, count = re.subn(r"(?<![\d.])" + display + r"(?![\d.])", lambda _: printed, prose, count=1)
            if not count:
                prose += " " + printed
        lines.append(prose)
    return "\n".join(lines)


def equation_reward(completions, **kwargs):
    scores = []
    for completion in completions:
        text = completion[0]["content"]
        shape = exact_structure.fullmatch(text)
        if shape is None or len(shape.group(2)) > 24:
            scores.append(0.0)
            continue
        blocks = re.findall(r"\[([^\[\]\n]{1,80})\]", shape.group(1))
        if not blocks or len(blocks) > 16:
            scores.append(0.0)
            continue
        values = [checked_equation(block) for block in blocks]
        final = Fraction(shape.group(2).replace(",", ""))
        # Duplicating a correct equation never increases the maximum reward.
        scores.append(float(all(v is not None for v in values) and values[-1] == final))
    return scores
'''


ANALYSIS = """
Supervised warm-up uses the fitting split's worked solutions. Calculator annotations are rendered
as readable bracketed equations, including annotations whose calculation is absent from the prose.
Both prompt demonstrations quote questions from verified fitting rows. GRPO then optimizes the
same adapter with weights 4.0 for numerical correctness, 0.5 for format and 0.25 for a valid
equation trace. The arithmetic check covers signed decimals, parentheses and the four basic
operations with standard precedence. It requires the last
equation's value to agree with the generated final answer. It is a training signal for local
arithmetic. A mathematically valid trace can still choose the wrong quantities. Ablations would
remove the arithmetic reward, equation formatting or demonstrations one at a time while fixing
the other settings and evaluating on the same held-out questions.
"""


def report_diagnostics(ns, ids, responses):
    """Independent numeric scoring of held-out training rows, grouped by complexity."""
    from collections import defaultdict
    from decimal import Decimal, InvalidOperation

    def numeric(text):
        if text is None:
            return None
        try:
            value = Decimal(str(text).replace(",", "").strip())
        except InvalidOperation:
            return None
        return value if value.is_finite() else None

    buckets = defaultdict(list)
    groups = defaultdict(list)
    for round_rows in responses:
        for idx, row in zip(ids, round_rows, strict=True):
            expected = numeric(row["expected"])
            if expected is None:
                raise ValueError("A held-out reference is not a finite number.")
            raw = row.get("response") or []
            raw = [raw] if isinstance(raw, str) else raw
            samples = [numeric(ns["extract_answer"](text)[0]) for text in raw]
            votes_hit = numeric(row.get("predicted")) == expected
            observations = (int(bool(samples) and samples[0] == expected),
                            sum(v == expected for v in samples) / len(samples) if samples else 0,
                            int(votes_hit), int("error_message" in row))
            buckets[ns["tiers"][idx]].append(observations)
            groups[ns["families"][idx]].append(votes_hit)
    report = {}
    print("Held-out numeric accuracy by annotated operation count")
    print("Tier   Rows   First sample   All completions   Vote   Errors")
    for tier, values in sorted(buckets.items()):
        first, completion, voted, errors = map(sum, zip(*values))
        size = len(values)
        label = {2: "<=2", 5: ">=5"}.get(tier, str(tier))
        report[label] = dict(rows=size, first_sample=first/size, completions=completion/size,
                             voted=voted/size, errors=errors)
        print(f"{label:>4} {size:6d} {first/size:14.2%} {completion/size:17.2%} {voted/size:7.2%} {errors:6d}")
    family_mean = sum(sum(values)/len(values) for values in groups.values()) / len(groups)
    print(f"Mean vote accuracy counting each of {len(groups)} families equally: {family_mean:.2%}")
    return {"tiers": report, "family_count": len(groups), "family_macro_solve": family_mean}


def override_candidate(original_config, original_warmup):
    config = original_config.replace('"max_steps": 650', '"max_steps": 1000').replace(
        '["max_steps"] = 420', '["max_steps"] = 900')
    assert config != original_config and '"max_steps": 1000' in config and '["max_steps"] = 900' in config
    config += ('\nrecipe_dic["grpo_config"]["reward_weights"] = [0.5, 4.0, 0.25]\n'
               'recipe_dic["dataset_config"].update(v2_confirm_questions=384, '
               'confirm_questions=384, confirm_per_operation_tier=96)\n')
    old = 're.sub(r"<<[^<>]*>>", "", example["answer"].split("####", 1)[0]).strip()'
    assert old in original_warmup
    return config, original_warmup.replace(old, 'reference_rationale(example["answer"])')


def finish_notebook(nb, get, put):
    put(nb, 19, get(nb, 19) + "\nfrom fractions import Fraction")
    put(nb, 50, get(nb, 50) + "\n" + EQUATIONS)
    original = get(nb, 57)
    targets = "[format_reward, correctness_reward]"
    assert original.count(targets) == 1
    put(nb, 57, original.replace(targets, "[format_reward, correctness_reward, equation_reward]"))
    return nb


DIAGNOSE = '''
    if args.action == "diagnose":
        import json as _json
        import random as _random
        import re as _re
        from datasets import load_dataset as _load
        from transformers import AutoTokenizer
        import os as _os
        ns = {"load_dataset": _load, "re": _re, "random": _random,
              "recipe_dic": {"dataset_config": {"split_seed": 3407}}}
        execute(nb, ns, [36, 38, 41])
        cell = source(nb, 43).replace('load_dataset("openai/gsm8k", "main")',
                                      '{"train": load_dataset("openai/gsm8k", "main", split="train")}')
        exec(compile(cell, "<train-only diagnostic>", "exec"), ns)
        model_path = _os.path.expandvars("$HOME/reasoning-and-agents-shared/huggingface/models/Qwen2-1.5B-Instruct")
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        lengths = []
        for q in ns["raw_train"]["question"]:
            messages = [{"role":"system","content":ns["system_prompt"]},{"role":"user","content":q}]
            lengths.append(len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)))
        print("Train-only prompt tokens: maximum", max(lengths), "over 512", sum(n > 512 for n in lengths))
        print(_json.dumps(ns["split_cfg"], indent=2))
        return
'''


def candidate_script(code):
    code = code.replace('["prepare", "train", "screen", "confirm"]',
                        '["prepare", "diagnose", "train", "screen", "confirm"]')
    code = code.replace("choices=[3, 5, 7]", "choices=[5, 9]").replace("p02_sft_grpo_v2", "p02_sft_grpo_v3")
    code = code.replace('    if args.action == "prepare":', DIAGNOSE + '\n    if args.action == "prepare":')
    needle = '        write_json(path, result)'
    if code.count(needle) != 1:
        raise ValueError("Candidate development result format differs from v2.")
    code = code.replace(needle, '        result["numeric_diagnostics"] = report_diagnostics(ns, ids, responses)\n'
                        + needle)
    addon = '''
from p02_recipe_v3 import (ANALYSIS, SPLIT, finish_notebook, override_candidate, prompt_source, report_diagnostics)
CONFIG, WARMUP = override_candidate(CONFIG, WARMUP)
PROMPT = prompt_source()
build_initial = build
def build(template, samples, temperature):
    return finish_notebook(build_initial(template, samples, temperature), source, set_source)
'''
    return code.replace('if __name__ == "__main__":', addon + '\nif __name__ == "__main__":')


def finalizer_script(code):
    changes = (
        ("p02_sft_grpo_v2", "p02_sft_grpo_v3"), ("choices=[3, 5, 7]", "choices=[5, 9]"),
        ("(3, 5, 7) if k in rates", "(5, 9) if k in rates"),
        ("420", "900"), ("421", "901"), ("650", "1000"),
        ('    eligible = int(stage["sft_eligible_rows"])',
         '    all_ids = sum((ids[k] for k in ("screen", "previous_confirm", "v2_confirm", "confirm")), [])\n'
         '    course.require(len(ids["v2_confirm"]) == 384 and len(all_ids) == len(set(all_ids)) == 1280,\n'
         '                   "The old and new held-out rows overlap.")\n'
         '    eligible = int(stage["sft_eligible_rows"])'),
    )
    for old, new in changes:
        if old not in code:
            raise ValueError(f"Unrecognized v2 finalizer at {old!r}")
        code = code.replace(old, new)
    needle = "    candidate.set_source(nb, 72,"
    diagnostics = '''    diagnostics = course.read_json(confirm)["numeric_diagnostics"]
    if sampling["n"] == args.samples:
        selection += ("\\n\\nConfirmation accuracy on numerical answers, grouped by reference calculation depth. "
                      "Each tier contains 96 questions.\\n\\n"
                      "| Operations | First sample | All completions | Vote |\\n|---|---:|---:|---:|")
        for label in ("<=2", "3", "4", ">=5"):
            item = diagnostics["tiers"][label]
            course.require(item["rows"] == 96, "Unexpected confirmation tier size.")
            selection += (f"\\n| {label} | {item['first_sample']:.2%} | {item['completions']:.2%} | "
                          f"{item['voted']:.2%} |")
        selection += (f"\\n\\nCounting each of the {diagnostics['family_count']} held-out families equally, "
                      f"mean numerical vote accuracy was {diagnostics['family_macro_solve']:.2%}.")
'''
    if code.count(needle) != 1:
        raise ValueError("Expected the v2 analysis insertion point.")
    code = code.replace(needle, diagnostics + needle)
    start = code.index('        "Before training,')
    end = code.index('        f"After length filtering,', start)
    return code[:start] + '''        "Screening uses the original 128 training-split questions. Both earlier sets of 384 "
        "confirmation questions were also excluded. The new 384-question confirmation set "
        "contains 96 questions per operation-count tier (at most two, three, four, or at least five). "
        "Whole calculation families were held out. These families use target units, operation order "
        "and reuse of intermediate values as a reproducible proxy for related problem structures. "
        "Neither fitting rows, the demonstrations nor screening questions share a confirmation family. "
''' + code[end:]


def stage(destination, baseline, backup):
    names = ("p02_candidate.py", "p02_finalize.py", "p02_dev_compare.py", "p02_jhub.py")
    if baseline.is_dir():
        originals = {n: (baseline / n).read_text(encoding="utf-8") for n in names}
    else:
        with tarfile.open(backup) as archive:
            originals = {n: archive.extractfile("p02_tools_v2/" + n).read().decode("utf-8") for n in names}
    files = dict(originals)
    files["p02_candidate.py"] = candidate_script(originals["p02_candidate.py"])
    files["p02_finalize.py"] = finalizer_script(originals["p02_finalize.py"])
    files["p02_recipe_v3.py"] = Path(__file__).read_text(encoding="utf-8")
    for name, body in files.items():
        compile(body, name, "exec")
    if destination.exists():
        if all((destination / n).is_file() and (destination / n).read_text(encoding="utf-8") == s
               for n, s in files.items()):
            return
        raise ValueError(f"Existing tools differ at {destination}; choose a fresh destination.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        prepared = Path(temp) / "staged"
        prepared.mkdir()
        for name, body in files.items():
            (prepared / name).write_text(body, encoding="utf-8")
        prepared.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tools-dir", type=Path, default=Path("p02_tools_v3"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("p02_tools_v2"))
    parser.add_argument("--backup", type=Path, default=Path("P02_000000000_validated_candidate_2.tar.gz"))
    args = parser.parse_args()
    stage(args.tools_dir.resolve(), args.baseline_dir, args.backup)
    print(f"Staged v3 tools at {args.tools_dir.resolve()}")
