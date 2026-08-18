"""
Step 4d: The full acoustic model.

Just wires encoder.py + decoder.py (which already contains attention.py)
together, and adds a loss function.

LOSS FUNCTION explained:
  Two things need to be correct: (1) the actual mel values (did it
  predict the right sound), and (2) when to stop (did it predict speech
  for exactly as long as the real clip, not too short or too long).

  - Mel loss: simple L1 (mean absolute error) between predicted and
    real mel spectrogram, but ONLY on real (non-padded) frames -- we
    mask out the padded region so the model isn't punished/rewarded
    for the meaningless zeros we added just for batching.
  - Stop loss: binary cross-entropy. The target is 0 for every real
    frame and 1 for the frame where the clip ends (and everything after,
    if you want -- here we mark just the final real frame as the
    "stop here" signal).
"""

import torch
import torch.nn as nn

from encoder import Encoder
from decoder import Decoder


class TacotronMini(nn.Module):
    def __init__(self, vocab_size: int, n_mels: int = 80, encoder_dim: int = 256, decoder_dim: int = 256):
        super().__init__()
        self.encoder = Encoder(vocab_size, embed_dim=encoder_dim, hidden_dim=encoder_dim)
        self.decoder = Decoder(n_mels=n_mels, encoder_dim=encoder_dim, decoder_dim=decoder_dim)

    def forward(self, text, text_lengths, mel_targets):
        text_mask = make_padding_mask(text_lengths, text.size(1))  # True at PAD positions
        encoder_outputs = self.encoder(text, text_lengths)
        mel_out, stop_out, alignments = self.decoder(encoder_outputs, text_mask, mel_targets)
        return mel_out, stop_out, alignments

    @torch.no_grad()
    def generate(self, text, max_steps=1000, stop_threshold=0.5):
        """text: (1, T_text) integer tensor, a single sentence, no padding needed."""
        self.eval()
        text_lengths = torch.LongTensor([text.size(1)]).to(text.device)
        text_mask = make_padding_mask(text_lengths, text.size(1))
        encoder_outputs = self.encoder(text, text_lengths)
        mel_out, alignments = self.decoder.infer(
            encoder_outputs, text_mask, max_steps=max_steps, stop_threshold=stop_threshold
        )
        return mel_out, alignments


def make_padding_mask(lengths: torch.LongTensor, max_len: int) -> torch.BoolTensor:
    """lengths=[3,5], max_len=5 -> [[F,F,F,T,T],[F,F,F,F,F]]  (True = padding)"""
    batch = lengths.size(0)
    idx = torch.arange(max_len, device=lengths.device).unsqueeze(0).expand(batch, -1)
    return idx >= lengths.unsqueeze(1)


def guided_attention_loss(alignments, text_lengths, mel_lengths, g=0.2):
    """
    Penalizes attention weight placed far from the "expected" diagonal.

    Intuition: if a clip has T_mel frames and T_text characters, a frame
    at relative position (t/T_mel) SHOULD roughly attend to the
    character at relative position (n/T_text) when the two ratios are
    close -- i.e. we expect speech to move through the text at a
    roughly steady pace. We build a penalty matrix that's near 0 along
    that diagonal and near 1 far from it, then multiply it elementwise
    by the actual attention weights: any weight placed far from the
    diagonal gets penalized heavily, any weight placed near it is
    barely penalized at all. This doesn't force an exact diagonal (real
    speech isn't perfectly linear), just discourages wild jumps.

    g controls how "wide" the allowed band around the diagonal is --
    smaller g = stricter, larger g = more lenient.
    """
    alignments = alignments.float()
    batch, T_mel, T_text = alignments.shape
    device = alignments.device

    losses = []
    for b in range(batch):
        n_mel, n_text = mel_lengths[b].item(), text_lengths[b].item()
        t_idx = torch.arange(n_mel, device=device).float() / max(n_mel - 1, 1)
        n_idx = torch.arange(n_text, device=device).float() / max(n_text - 1, 1)
        # penalty[t, n] = 1 - exp(-(t_ratio - n_ratio)^2 / (2*g^2))
        diff = t_idx.unsqueeze(1) - n_idx.unsqueeze(0)  # (n_mel, n_text)
        penalty = 1.0 - torch.exp(-(diff ** 2) / (2 * g ** 2))

        weights = alignments[b, :n_mel, :n_text]
        losses.append((weights * penalty).mean())

    return torch.stack(losses).mean()


def compute_loss(mel_out, stop_out, alignments, mel_targets, mel_lengths, text_lengths):
    """
    mel_out, mel_targets: (batch, n_mels, T_mel)
    stop_out            : (batch, T_mel)
    alignments          : (batch, T_mel, T_text)
    mel_lengths         : (batch,) real length of each clip
    text_lengths        : (batch,) real length of each transcript
    """
    batch, n_mels, T_mel = mel_out.shape
    mel_mask = ~make_padding_mask(mel_lengths, T_mel)  # True at REAL (non-padded) frames
    mel_mask_expanded = mel_mask.unsqueeze(1).expand(-1, n_mels, -1)  # broadcast over mel bins

    mel_loss = nn.functional.l1_loss(
        mel_out[mel_mask_expanded], mel_targets[mel_mask_expanded]
    )

    # stop targets: 0 everywhere, 1 at the last REAL frame of each clip
    stop_targets = torch.zeros(batch, T_mel, device=mel_out.device)
    for b in range(batch):
        stop_targets[b, mel_lengths[b] - 1] = 1.0
    stop_loss = nn.functional.binary_cross_entropy_with_logits(stop_out, stop_targets)

    attn_loss = guided_attention_loss(alignments, text_lengths, mel_lengths)

    total = mel_loss + stop_loss + attn_loss
    return total, mel_loss.item(), stop_loss.item(), attn_loss.item()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from text_processing import SYMBOLS
    from dataset import LJSpeechDataset, collate_fn
    from torch.utils.data import DataLoader

    torch.manual_seed(0)

    # --- point this at YOUR real data ---
    csv_path = "../LJSpeech-1.1/metadata.csv"
    wav_dir = "../LJSpeech-1.1/wavs"

    dataset = LJSpeechDataset(csv_path, wav_dir)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    batch = next(iter(loader))

    model = TacotronMini(vocab_size=len(SYMBOLS))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {n_params:,} trainable parameters\n")

    mel_out, stop_out, alignments = model(batch["text"], batch["text_lengths"], batch["mel"])
    print(f"Input text shape  : {batch['text'].shape}")
    print(f"Target mel shape  : {batch['mel'].shape}")
    print(f"Predicted mel shape: {mel_out.shape}")
    print(f"Alignments shape  : {alignments.shape}\n")

    total_loss, mel_loss, stop_loss, attn_loss = compute_loss(
        mel_out, stop_out, alignments, batch["mel"], batch["mel_lengths"], batch["text_lengths"]
    )
    print(f"Mel loss : {mel_loss:.4f}")
    print(f"Stop loss: {stop_loss:.4f}")
    print(f"Attn loss: {attn_loss:.4f}")
    print(f"Total loss: {total_loss.item():.4f}")
    print()
    print("This loss is from an UNTRAINED (randomly initialized) model, so it")
    print("should be fairly high -- what matters is that the forward pass runs")
    print("end-to-end on your REAL data without shape errors. That's the proof")
    print("this architecture is ready to actually train.")