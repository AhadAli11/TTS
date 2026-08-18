"""
Step 1: Text processing.

A neural network only understands numbers. This module turns a raw
English sentence into a sequence of integers, where each integer
represents one character.

Why characters and not words?
    If we used whole words as tokens, our vocabulary would need to cover
    every English word (~170,000+), most of which would appear only a
    handful of times in a 24-hour dataset like LJ Speech. Characters give
    us a tiny, fixed vocabulary (~40 symbols) and the model instead learns
    pronunciation patterns from repetition (e.g. it will see "tion" say
    /shun/ hundreds of times).

    Later, once this pipeline works end-to-end, the natural upgrade is to
    convert text to *phonemes* first (e.g. "read" -> "R IY1 D") using a
    tool like espeak-ng. That removes English's messy spelling-to-sound
    irregularities. We'll do that as an upgrade once the character-based
    version is working -- don't skip straight there, since debugging a
    phoneme pipeline before you've seen ANY version train is much harder.
"""

import re

# Every symbol our model is allowed to see. Anything not in this list gets
# dropped during cleaning. Index 0 is reserved for padding (explained in
# the dataset module) so real symbols start at index 1.
_PAD = "_"
_EOS = "~"  # end-of-sequence marker, tells the model "stop generating"
_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 .,!?'-"

SYMBOLS = [_PAD] + list(_CHARS) + [_EOS]
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL = {i: s for i, s in enumerate(SYMBOLS)}

PAD_ID = SYMBOL_TO_ID[_PAD]
EOS_ID = SYMBOL_TO_ID[_EOS]


def clean_text(text: str) -> str:
    """Lowercase, expand a few common abbreviations, and strip anything
    outside our symbol set. LJ Speech is read from public-domain texts,
    so it contains things like "Mr.", "$10", "1900s" -- real production
    systems have a much bigger set of these rules (a "text normalizer"),
    but this covers enough to get started."""
    text = text.lower()

    abbreviations = {
        "mr.": "mister",
        "mrs.": "misess",
        "dr.": "doctor",
        "no.": "number",
        "st.": "saint",
        "vs.": "versus",
        "etc.": "et cetera",
    }
    for abbr, full in abbreviations.items():
        text = text.replace(abbr, full)

    # collapse multiple spaces, strip anything not in our symbol set
    text = re.sub(r"\s+", " ", text)
    text = "".join(c for c in text if c in _CHARS)
    return text.strip()


def text_to_sequence(text: str) -> list[int]:
    """'hi!' -> [ids...] + EOS_ID"""
    cleaned = clean_text(text)
    return [SYMBOL_TO_ID[c] for c in cleaned] + [EOS_ID]


def sequence_to_text(sequence: list[int]) -> str:
    """Inverse of the above, mostly useful for debugging."""
    return "".join(ID_TO_SYMBOL[i] for i in sequence if i not in (PAD_ID, EOS_ID))


if __name__ == "__main__":
    # Quick sanity check -- run this file directly to see it work.
    examples = [
        "Hello, world!",
        "Dr. Smith arrived at 10 a.m.",
        "The quick brown fox jumps over the lazy dog.",
    ]
    print(f"Vocabulary size: {len(SYMBOLS)} symbols")
    print(f"Symbols: {SYMBOLS}\n")

    for text in examples:
        seq = text_to_sequence(text)
        recovered = sequence_to_text(seq)
        print(f"Original : {text}")
        print(f"Cleaned  : {clean_text(text)}")
        print(f"Sequence : {seq}")
        print(f"Recovered: {recovered}\n")