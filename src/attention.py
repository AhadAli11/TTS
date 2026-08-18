"""
Step 4b: Attention.

The core problem attention solves: text and audio have DIFFERENT
lengths, and the mapping between them isn't fixed. The word "cat" might
take 0.3 seconds if spoken quickly, or 0.8 seconds if drawn out -- and
different letters get different amounts of time (vowels are usually
held longer than consonants).

At every single decoder step (i.e. for every output mel frame), the
attention mechanism looks at all encoder positions (all characters) and
computes a score for "how relevant is this character to the sound I'm
generating right now?" Those scores get turned into weights that sum to
1 (softmax), and we take a weighted average of the encoder outputs --
this weighted average is called the "context vector." It's a summary of
"what to say right now," even though the model isn't rigidly locked to
one single character at a time.

This is a simplified (non-location-sensitive) Bahdanau-style attention.
The production upgrade (used in real Tacotron2) adds a "location"
feature -- the attention weights from the PREVIOUS step -- so the model
naturally tends to move forward through the text instead of getting
stuck repeating a word or skipping one. Worth adding once this baseline
trains, since it's the #1 fix for repeated/skipped words in output.
"""

import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, encoder_dim: int = 256, decoder_dim: int = 256, attn_dim: int = 128):
        super().__init__()
        # project the decoder's current state and every encoder output
        # into a shared space so we can compare them
        self.query_proj = nn.Linear(decoder_dim, attn_dim)
        self.key_proj = nn.Linear(encoder_dim, attn_dim)
        self.energy_proj = nn.Linear(attn_dim, 1)

    def forward(self, decoder_state, encoder_outputs, text_mask):
        """
        decoder_state  : (batch, decoder_dim)      -- "where am I in the sentence"
        encoder_outputs: (batch, T_text, encoder_dim)
        text_mask      : (batch, T_text) bool, True at PADDED positions
                          (so we can force their attention score to ~0)
        returns:
            context: (batch, encoder_dim) -- weighted summary of encoder_outputs
            weights: (batch, T_text)      -- the attention distribution itself
                                              (useful to visualize! a good model
                                              produces a clean diagonal line when
                                              plotted, no repeats/skips)
        """
        query = self.query_proj(decoder_state).unsqueeze(1)  # (batch, 1, attn_dim)
        keys = self.key_proj(encoder_outputs)                 # (batch, T_text, attn_dim)

        energy = self.energy_proj(torch.tanh(query + keys)).squeeze(-1)  # (batch, T_text)
        energy = energy.masked_fill(text_mask, float("-inf"))  # padded positions get ~0 weight

        weights = torch.softmax(energy, dim=1)  # (batch, T_text), sums to 1 per example
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (batch, encoder_dim)

        return context, weights


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, T_text, encoder_dim, decoder_dim = 2, 10, 256, 256

    attn = Attention(encoder_dim, decoder_dim)
    encoder_outputs = torch.randn(batch, T_text, encoder_dim)
    decoder_state = torch.randn(batch, decoder_dim)

    # mimic dataset.py's padding: example 0 has all 10 real, example 1 only 6 real
    text_mask = torch.zeros(batch, T_text, dtype=torch.bool)
    text_mask[1, 6:] = True  # mark positions 6-9 as padding for example 1

    context, weights = attn(decoder_state, encoder_outputs, text_mask)
    print(f"Context shape: {context.shape}  (batch, encoder_dim)")
    print(f"Weights shape: {weights.shape}  (batch, T_text)")
    print(f"Weights sum per example (should be ~1.0): {weights.sum(dim=1).tolist()}")
    print(f"Weights on PADDED positions for example 1 (should be ~0): {weights[1, 6:].tolist()}")