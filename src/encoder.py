"""
Step 4a: The Encoder.

Job: turn a sequence of character IDs into a sequence of feature vectors
that capture "what sound each character should make, given its
neighbors." E.g. the 'c' in "cat" vs the 'c' in "chat" need different
representations -- the encoder is what lets nearby letters influence
each other's representation before we generate any audio.

Three sub-stages, each doing a different job:
  1. Embedding    -- turn each integer ID into a learned vector (this
                      replaces our one-hot-ish integers with dense,
                      trainable representations)
  2. Conv1D stack -- let each position "see" a few neighbors on each
                      side (a local context window), useful for things
                      like "th" or "ch" behaving as one sound-unit
  3. BiLSTM       -- let information flow across the WHOLE sentence in
                      both directions, so e.g. a question mark at the
                      end can influence pitch prediction at the start
"""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 256, hidden_dim: int = 256):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # 3 conv layers, each looking at a window of 5 neighboring
        # characters. Padding keeps the sequence length unchanged.
        conv_layers = []
        for _ in range(3):
            conv_layers += [
                nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2),
                nn.BatchNorm1d(embed_dim),
                nn.ReLU(),
                nn.Dropout(0.5),
            ]
        self.convs = nn.Sequential(*conv_layers)

        # bidirectional -> output hidden_dim*2 (forward + backward concatenated)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim // 2, batch_first=True, bidirectional=True
        )

    def forward(self, text: torch.LongTensor, text_lengths: torch.LongTensor):
        """
        text: (batch, T_text) integer IDs
        text_lengths: (batch,) real (unpadded) lengths
        returns: (batch, T_text, hidden_dim) encoder outputs
        """
        x = self.embedding(text)              # (batch, T_text, embed_dim)
        x = x.transpose(1, 2)                  # (batch, embed_dim, T_text) -- conv wants channels second
        x = self.convs(x)
        x = x.transpose(1, 2)                  # back to (batch, T_text, embed_dim)

        # pack_padded_sequence tells the LSTM to skip the padded positions
        # entirely rather than wastefully processing zeros
        packed = nn.utils.rnn.pack_padded_sequence(
            x, text_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        return outputs  # (batch, T_text, hidden_dim)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from text_processing import SYMBOLS

    torch.manual_seed(0)
    encoder = Encoder(vocab_size=len(SYMBOLS))

    # fake a small batch: 2 sentences, lengths 10 and 6, padded to 10
    fake_text = torch.randint(1, len(SYMBOLS) - 1, (2, 10))
    fake_lengths = torch.LongTensor([10, 6])

    out = encoder(fake_text, fake_lengths)
    print(f"Input text shape : {fake_text.shape}")
    print(f"Encoder output   : {out.shape}  (batch, T_text, hidden_dim)")
    print("This confirms the encoder turns each character position into")
    print("a 256-dim vector that has 'seen' its neighbors via conv + BiLSTM.")