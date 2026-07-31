"""
Rule-based gloss-sequence -> English baseline.

This is intentionally the FIRST thing you build and demo for Stage B, before
any neural seq2seq model. It is transparent, debuggable, and defensible: you
can point to exactly which rule fired for any given output, which matters a
lot in a viva/demo setting.

IMPORTANT — honesty about what this can and can't do:
ASL grammar differs from English in real, systematic ways (e.g. topic-comment
structure, non-manual markers for questions/negation that aren't captured by
manual signs at all, classifier predicates, etc.). A small set of hand-written
reordering rules will only correctly handle a subset of real ASL sentence
structures — this is a defensible ENGINEERING BASELINE, not a claim that
grammar-general ASL->English translation has been solved. Report its accuracy
honestly (BLEU on your test set) rather than assuming it "understands grammar"
in general.

The rules below are ILLUSTRATIVE STARTING POINTS based on commonly-cited,
simplified ASL sentence patterns (topic-comment ordering, time-first ordering,
pronoun/verb simplification). I am not citing a specific verified linguistics
paper for each rule — treat these as a reasonable starting scaffold to refine
against your own labeled gloss->English pairs, not as linguistically certified
ground truth.
"""

from typing import List

# Very small illustrative dictionary of function words ASL typically omits
# that English requires (articles, "to be" verbs, etc.). Extend this based on
# actual errors you observe in your own test set.
ARTICLES_TO_INSERT_BEFORE_NOUNS = {"STORE", "HOUSE", "CAR", "BOOK", "SCHOOL"}

# Illustrative pronoun normalization (gloss token -> English pronoun).
PRONOUN_MAP = {
    "ME": "I",
    "YOU": "you",
    "HE": "he",
    "SHE": "she",
    "THEY": "they",
    "WE": "we",
}

# Illustrative time-word set: ASL commonly signs time expressions FIRST in the
# sentence ("TOMORROW I GO STORE" -> "I will go to the store tomorrow"), a
# commonly cited but simplified pattern — verify against your own data.
TIME_WORDS = {"YESTERDAY", "TODAY", "TOMORROW", "NOW", "LATER"}


def _apply_pronoun_mapping(glosses: List[str]) -> List[str]:
    return [PRONOUN_MAP.get(g, g) for g in glosses]


def _move_time_word_to_end_with_tense(glosses: List[str]):
    """
    If a time word appears (typically first, per ASL ordering), move it to
    the end of the sentence and pick a simple future/past/present tense
    marker for the main verb accordingly. This is a coarse heuristic, not a
    real tense/aspect system.
    """
    time_word = None
    remaining = []
    for g in glosses:
        if g in TIME_WORDS and time_word is None:
            time_word = g
        else:
            remaining.append(g)

    tense_hint = None
    if time_word == "TOMORROW":
        tense_hint = "future"
    elif time_word == "YESTERDAY":
        tense_hint = "past"

    return remaining, time_word, tense_hint


def _insert_article_before_known_nouns(glosses: List[str]) -> List[str]:
    output = []
    for g in glosses:
        if g.upper() in ARTICLES_TO_INSERT_BEFORE_NOUNS:
            output.append("the")
        output.append(g)
    return output


def _apply_simple_tense(sentence_words: List[str], tense_hint: str) -> List[str]:
    """Very coarse: prefix a modal for future tense. Does not conjugate verbs properly."""
    if tense_hint == "future" and sentence_words:
        return ["will"] + sentence_words
    return sentence_words


def gloss_to_english(gloss_sequence: List[str]) -> str:
    """
    Main entry point: takes a list of gloss tokens (as produced by
    gloss_sequence_decoder.py) and returns a best-effort English sentence
    string using hand-written rules.

    Example:
        >>> gloss_to_english(["TOMORROW", "ME", "GO", "STORE"])
        'will I go the store tomorrow'   # illustrative, not grammatically perfect —
                                          # see module docstring for why
    """
    if not gloss_sequence:
        return ""

    glosses = [g.upper() for g in gloss_sequence]
    glosses = _apply_pronoun_mapping(glosses)
    remaining, time_word, tense_hint = _move_time_word_to_end_with_tense(glosses)
    remaining = _insert_article_before_known_nouns(remaining)
    remaining = _apply_simple_tense(remaining, tense_hint)

    words = [w if w in ("I",) else w.lower() if w.isupper() and len(w) > 1 and w not in PRONOUN_MAP.values() else w for w in remaining]
    # Simplify casing: keep mapped pronouns as-is, lowercase remaining gloss tokens
    words = [w if w == "I" else (w.lower() if w.isupper() else w) for w in remaining]

    if time_word:
        words.append(time_word.lower())

    sentence = " ".join(words)
    return sentence[0].upper() + sentence[1:] if sentence else sentence


if __name__ == "__main__":
    # Quick manual sanity check — NOT a unit test (see tests/test_grammar_rules.py for that)
    examples = [
        ["ME", "GO", "STORE"],
        ["TOMORROW", "ME", "GO", "STORE"],
        ["YOU", "WANT", "EAT"],
    ]
    for ex in examples:
        print(f"{ex}  ->  {gloss_to_english(ex)}")
