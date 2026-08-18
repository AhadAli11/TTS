
"""
Builds LJSpeech-1.1/metadata_subset.csv containing only the N shortest
clips (by transcript character count, as a cheap proxy for audio length).

Why shortest, not random: the decoder's per-frame loop is what's slow on
CPU, and its cost scales directly with how many mel frames each clip has.
Short clips = few frames = fast steps = you actually see the alignment
plot evolve within a reasonable time, instead of waiting hours per epoch.

This does NOT touch your real metadata.csv -- it just writes a new,
smaller file alongside it. Your full dataset is untouched and ready to
use once you have a GPU.
"""

import csv

SRC = "../LJSpeech-1.1/metadata.csv"
DST = "../LJSpeech-1.1/metadata_subset.csv"
N = 200  # try 300 first; drop to 100-150 if it's still too slow

rows = []
with open(SRC, "r", encoding="utf-8") as f:
    reader = csv.reader(f, delimiter="|")
    for row in reader:
        if len(row) >= 2:
            rows.append(row)

rows.sort(key=lambda r: len(r[1]))  # shortest transcript first
subset = rows[:N]

with open(DST, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter="|")
    writer.writerows(subset)

lengths = [len(r[1]) for r in subset]
print(f"Wrote {len(subset)} clips to {DST}")
print(f"Transcript char length range in subset: {min(lengths)}-{max(lengths)}")
print(f"(Compare to full dataset range: {min(len(r[1]) for r in rows)}-{max(len(r[1]) for r in rows)})")