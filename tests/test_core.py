# SPDX-License-Identifier: CC0-1.0
from ojas.core import AMBIGUOUS, decide
from ojas.prompt import build_prompt, continuation


def test_decide_answers_and_abstains():
    d = decide(["yes", "no"], [-0.1, -3.0], threshold=0.7)
    assert d.answer == "yes" and not d.abstained and abs(sum(d.probs.values()) - 1) < 1e-9
    d = decide(["yes", "no"], [-0.69, -0.70], threshold=0.7)
    assert d.answer == AMBIGUOUS and d.abstained


def test_prompt_ends_at_assistant_header():
    p = build_prompt("Is this safe?\n", ["yes", "no"])
    assert p.endswith("<|im_start|>assistant\n") and "exactly one of: yes, no." in p
    assert continuation("yes") == "yes<|im_end|>"
