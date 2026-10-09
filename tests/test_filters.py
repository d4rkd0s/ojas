# SPDX-License-Identifier: CC0-1.0
from ojas.filters import check


def test_good_answer_passes():
    assert check("Water boils at 100 C at sea level. Altitude lowers that point.") == []


def test_markdown_and_list_fail():
    assert "markdown" in check("- one. Two. Three.")
    assert "markdown" in check("Use **bold** here. Then stop.")


def test_sentence_bounds():
    assert "too_few_sentences" in check("Just one sentence.")
    assert "too_many_sentences" in check("A. B. C. D.")


def test_preamble_and_unterminated():
    assert "preamble" in check("Sure! Here it is. Done.")
    assert "unterminated" in check("It works. Mostly because")


def test_token_cap():
    assert "too_long" in check("A b. C d.", count_tokens=lambda s: 61)
