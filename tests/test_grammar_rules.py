"""
Tests for grammar_rules.py.

These tests check that the rule-based transformations behave predictably
(pronoun mapping, time-word reordering, article insertion) — they are NOT
claims that the output is linguistically "correct" ASL->English translation
in general. See grammar_rules.py's module docstring for that caveat.
"""

from src.nlp.grammar_rules import gloss_to_english


def test_empty_sequence_returns_empty_string():
    assert gloss_to_english([]) == ""


def test_pronoun_mapping_applied():
    result = gloss_to_english(["ME", "GO", "SCHOOL"])
    assert "I" in result.split()


def test_time_word_moved_to_end():
    result = gloss_to_english(["TOMORROW", "ME", "GO", "STORE"])
    words = result.lower().split()
    assert words[-1] == "tomorrow"


def test_article_inserted_before_known_noun():
    result = gloss_to_english(["ME", "GO", "STORE"])
    assert "the" in result.lower().split()


def test_output_is_capitalized():
    result = gloss_to_english(["YOU", "WANT", "EAT"])
    assert result[0].isupper()
