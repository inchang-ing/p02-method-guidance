"""Bounded, target-aware arithmetic reward using training-only reference calculations."""
from fractions import Fraction
import re

from p02_reference_reward import ANNOTATIONS, BRACKETS, _remove_separators, equation_key


def reference_intermediates(solution,target,check):
    reasoning=solution.split('####',1)[0]
    match=re.search(r'<think>(.*?)</think>',reasoning,re.DOTALL)
    if match:reasoning=match[1]
    blocks=ANNOTATIONS.findall(reasoning) if '<<' in reasoning else BRACKETS.findall(reasoning)
    if len(blocks)>16:return frozenset()
    try:gold=Fraction(_remove_separators(str(target).strip()))
    except (ValueError,ZeroDivisionError):return frozenset()
    # The reference's last calculation for the final target is not an intermediate.
    if blocks and check(_remove_separators(blocks[-1]))==gold:blocks=blocks[:-1]
    return frozenset(key for block in blocks if (key:=equation_key(block,check)) is not None)


def tiered_equation_reward(completions,answer,worked_solution,*,correctness,shape,check):
    if len(completions)!=len(answer) or len(completions)!=len(worked_solution):
        raise ValueError('Completions, training answers and references must align exactly.')
    correct=correctness(completions,answer)
    if len(correct)!=len(completions):raise ValueError('Incorrect correctness-reward length.')
    scores=[]
    for completion,hit,target,reference in zip(completions,correct,answer,worked_solution,strict=True):
        text=completion[0]['content'];match=shape.fullmatch(text)
        if match is None or len(match[2])>24:
            scores.append(0.);continue
        reasoning=match[1];blocks=BRACKETS.findall(reasoning)
        if not blocks or len(blocks)>16:
            scores.append(0.);continue
        values=[check(_remove_separators(block)) for block in blocks]
        keys=[equation_key(block,check) for block in blocks]
        if hit:
            try:final=Fraction(_remove_separators(match[2].strip()))
            except (ValueError,ZeroDivisionError):
                scores.append(0.);continue
            balanced=reasoning.count('[')==reasoning.count(']')==len(blocks)
            scores.append(.25 if balanced and all(value is not None for value in values)
                and any(key is not None for key in keys) and values[-1]==final else 0.)
        else:
            references=reference_intermediates(reference,target,check)
            scores.append(.10 if any(key is not None and key in references for key in keys) else 0.)
    return scores
