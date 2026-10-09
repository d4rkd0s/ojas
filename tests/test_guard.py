# SPDX-License-Identifier: CC0-1.0
from ojas.guard import compliant, split_sentences, trim


def test_split_basic():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_abbreviation_not_split():
    assert len(split_sentences("Use e.g. a fork. Then eat.")) == 2


def test_trim_fires_on_four():
    text, fired = trim("A. B. C. D.")
    assert fired and text == "A. B. C."


def test_trim_leaves_two():
    text, fired = trim("A. B.")
    assert not fired and text == "A. B."


def test_compliance_window():
    assert compliant("A. B.") and compliant("A. B. C.")
    assert not compliant("A.") and not compliant("A. B. C. D.")
