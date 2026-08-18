"""
Step 3: Dataset and DataLoader.

This is the piece that connects text_processing.py and audio_processing.py
to PyTorch's training loop.

Key concept -- PADDING:
    Every audio clip and every sentence has a different length. But
    PyTorch wants to process a whole BATCH at once as one big tensor
    (e.g. 16 examples stacked together), and a tensor's dimensions must
    be rectangular -- every row the same length.

    The fix: find the longest item in the batch, and pad every shorter
    item with zeros up to that length. We also track the *real* length
    of each item, so the model knows to ignore the padded region (it's
    not real data, just filler to make the shapes line up).

    This is a universal pattern in sequence models (text, audio, video --
    anything variable-length), so it's worth understanding deeply here.
"""

import os
import csv

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader

from text_processing import text_to_sequence, PAD_ID
from audio_processing import wav_to_mel, SAMPLE_RATE


class LJSpeechDataset(Dataset):
    def __init__(self, csv_path: str, wav_dir: str):
        self.wav_dir = wav_dir
        self.items = []  # list of (wav_filename_id, text)

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                if len(row) < 2:
                    continue  # skip malformed/blank lines
                clip_id, transcription = row[0], row[1]
                self.items.append((clip_id, transcription))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        clip_id, text = self.items[idx]

        # --- text side ---
        text_seq = text_to_sequence(text)  # list[int]

        # --- audio side ---
        wav_path = os.path.join(self.wav_dir, f"{clip_id}.wav")
        wav, sr = sf.read(wav_path, dtype="float32")
        assert sr == SAMPLE_RATE, (
            f"{clip_id}.wav is {sr}Hz, expected {SAMPLE_RATE}Hz. "
            "LJ Speech should already be 22050Hz -- if you see this, "
            "double check the file wasn't re-encoded."
        )
        mel = wav_to_mel(wav)  # shape (N_MELS, T)

        return {
            "text": torch.LongTensor(text_seq),
            "mel": torch.FloatTensor(mel),
            "clip_id": clip_id,
        }


def collate_fn(batch: list[dict]) -> dict:
    """Takes a list of individual examples (from __getitem__) and stacks
    them into padded batch tensors.

    Why sort by text length? Not strictly required, but it groups
    similar-length examples together across batches during training,
    which reduces the *average* amount of wasted padding -- a minor
    efficiency trick, not a correctness requirement.
    """
    batch = sorted(batch, key=lambda x: len(x["text"]), reverse=True)

    text_lengths = torch.LongTensor([len(x["text"]) for x in batch])
    mel_lengths = torch.LongTensor([x["mel"].shape[1] for x in batch])

    max_text_len = text_lengths.max().item()
    max_mel_len = mel_lengths.max().item()
    n_mels = batch[0]["mel"].shape[0]

    text_padded = torch.full((len(batch), max_text_len), PAD_ID, dtype=torch.long)
    mel_padded = torch.zeros(len(batch), n_mels, max_mel_len, dtype=torch.float)

    clip_ids = []
    for i, item in enumerate(batch):
        t_len = len(item["text"])
        m_len = item["mel"].shape[1]
        text_padded[i, :t_len] = item["text"]
        mel_padded[i, :, :m_len] = item["mel"]
        clip_ids.append(item["clip_id"])

    return {
        "text": text_padded,          # (batch, max_text_len)
        "text_lengths": text_lengths,  # (batch,) -- real length before padding
        "mel": mel_padded,            # (batch, n_mels, max_mel_len)
        "mel_lengths": mel_lengths,    # (batch,)
        "clip_ids": clip_ids,
    }


if __name__ == "__main__":
    # Point this at the dummy dataset for now. Change these two paths to
    # your real LJSpeech-1.1/metadata.csv and LJSpeech-1.1/wavs once
    # you're testing on the real data.

    csv_path = "../LJSpeech-1.1/metadata.csv"
    wav_dir = "../LJSpeech-1.1/wavs"

    dataset = LJSpeechDataset(csv_path, wav_dir)
    print(f"Dataset size: {len(dataset)} clips\n")

    # look at one raw item before batching
    item = dataset[0]
    print(f"Single item '{item['clip_id']}':")
    print(f"  text shape: {item['text'].shape}  -> {item['text'].tolist()}")
    print(f"  mel shape : {item['mel'].shape}\n")

    # now batch all 3 together through the DataLoader
    loader = DataLoader(dataset, batch_size=3, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    print("Batched (padded) tensors:")
    print(f"  text        shape: {batch['text'].shape}")
    print(f"  text_lengths     : {batch['text_lengths'].tolist()}")
    print(f"  mel         shape: {batch['mel'].shape}")
    print(f"  mel_lengths      : {batch['mel_lengths'].tolist()}")
    print(f"  clip_ids         : {batch['clip_ids']}")
    print()
    print("Notice: every item in 'text' and 'mel' now has the SAME shape,")
    print("even though the original clips were different lengths -- the")
    print("shorter ones were zero-padded, and *_lengths tells the model")
    print("where the real data ends.")