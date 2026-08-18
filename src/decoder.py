"""
Step 4c: The Decoder.

Job: generate the mel spectrogram one frame (one time-slice) at a time.
At each step it:
  1. Takes the PREVIOUS mel frame it generated (or a zero frame, for the
     very first step) and runs it through a small "prenet"
  2. Uses attention to figure out which part of the text is relevant now
  3. Combines both into an LSTM cell to update its internal state
  4. Projects that state into: (a) the next mel frame, (b) a "stop"
     probability -- how likely it is that speech should end here

Why feed the previous OUTPUT back in as the next INPUT (autoregression)?
Speech is continuous -- how a sound is pronounced depends on what sound
came right before it (coarticulation). Without this feedback loop, each
frame would be generated independently and sound choppy/disconnected.

TRAINING vs INFERENCE mode:
  During training we use "teacher forcing" -- instead of feeding back
  the model's own (possibly wrong, especially early in training) output,
  we feed back the REAL previous frame from the ground-truth mel
  spectrogram. This stabilizes training a lot, since one early mistake
  won't cascade into every following frame being wrong too.
  During inference (actual generation, step 6 later) there's no ground
  truth, so we genuinely feed back the model's own previous prediction.
"""

import torch
import torch.nn as nn

from attention import Attention


class Decoder(nn.Module):
    def __init__(self, n_mels: int = 80, encoder_dim: int = 256, decoder_dim: int = 256):
        super().__init__()
        self.n_mels = n_mels
        self.decoder_dim = decoder_dim

        # small MLP that processes the previous mel frame before it enters the LSTM.
        # Dropout is kept ON even at inference here (a Tacotron2 trick) to add
        # a bit of noise that helps prevent the decoder from "locking in" too
        # rigidly on its own previous output.
        self.prenet = nn.Sequential(
            nn.Linear(n_mels, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.5),
        )

        self.attention = Attention(encoder_dim, decoder_dim)

        # input to this LSTM cell = prenet output (256) + attention context (encoder_dim)
        self.lstm_cell = nn.LSTMCell(256 + encoder_dim, decoder_dim)

        # from the LSTM's hidden state + context, predict the next mel frame
        self.mel_proj = nn.Linear(decoder_dim + encoder_dim, n_mels)
        # ...and a single number: probability that generation should STOP here
        self.stop_proj = nn.Linear(decoder_dim + encoder_dim, 1)

    def forward(self, encoder_outputs, text_mask, mel_targets):
        """
        encoder_outputs: (batch, T_text, encoder_dim)
        text_mask      : (batch, T_text) bool, True at padding
        mel_targets    : (batch, n_mels, T_mel) -- ground truth, used for
                          teacher forcing. Training-mode only.
        returns:
            mel_outputs : (batch, n_mels, T_mel) predicted mel spectrogram
            stop_outputs: (batch, T_mel) predicted stop-token logits
            alignments  : (batch, T_mel, T_text) attention weights per step
                          (this is what we'll plot later to sanity-check
                          that the model is learning to move steadily
                          through the text instead of getting stuck)
        """
        batch = encoder_outputs.size(0)
        T_mel = mel_targets.size(2)
        device = encoder_outputs.device

        # LSTM cell state starts at zero -- the decoder "knows nothing" at step 0
        h = torch.zeros(batch, self.decoder_dim, device=device)
        c = torch.zeros(batch, self.decoder_dim, device=device)
        # the very first "previous frame" is silence (all zeros) --
        # there's nothing spoken before the sentence starts
        prev_mel = torch.zeros(batch, self.n_mels, device=device)

        mel_outputs, stop_outputs, alignments = [], [], []

        for t in range(T_mel):
            prenet_out = self.prenet(prev_mel)                       # (batch, 256)
            context, weights = self.attention(h, encoder_outputs, text_mask)  # (batch, encoder_dim)

            lstm_input = torch.cat([prenet_out, context], dim=1)
            h, c = self.lstm_cell(lstm_input, (h, c))

            proj_input = torch.cat([h, context], dim=1)
            mel_frame = self.mel_proj(proj_input)      # (batch, n_mels)
            stop_logit = self.stop_proj(proj_input)     # (batch, 1)

            mel_outputs.append(mel_frame)
            stop_outputs.append(stop_logit.squeeze(1))
            alignments.append(weights)

            # TEACHER FORCING: use the REAL previous frame, not our own prediction
            prev_mel = mel_targets[:, :, t]

        mel_outputs = torch.stack(mel_outputs, dim=2)   # (batch, n_mels, T_mel)
        stop_outputs = torch.stack(stop_outputs, dim=1)  # (batch, T_mel)
        alignments = torch.stack(alignments, dim=1)      # (batch, T_mel, T_text)

        return mel_outputs, stop_outputs, alignments


    @torch.no_grad()
    def infer(self, encoder_outputs, text_mask, max_steps=1000, stop_threshold=0.5):
        """
        Generation mode: no ground-truth mel exists, so instead of
        teacher forcing we feed the model's OWN previous prediction back
        in as the next input. This is the actual real-world usage path
        -- training uses forward() above with teacher forcing, inference
        uses this.

        We stop generating once EITHER:
          - the predicted stop probability crosses stop_threshold, or
          - we hit max_steps (a safety limit, in case the model never
            confidently predicts "stop" -- which does happen, especially
            on an undertrained model or an unfamiliar sentence)
        """
        batch = encoder_outputs.size(0)
        assert batch == 1, "infer() is written for single-sentence generation (batch=1) for simplicity"
        device = encoder_outputs.device

        h = torch.zeros(batch, self.decoder_dim, device=device)
        c = torch.zeros(batch, self.decoder_dim, device=device)
        prev_mel = torch.zeros(batch, self.n_mels, device=device)

        mel_outputs, alignments = [], []

        for t in range(max_steps):
            prenet_out = self.prenet(prev_mel)
            context, weights = self.attention(h, encoder_outputs, text_mask)

            lstm_input = torch.cat([prenet_out, context], dim=1)
            h, c = self.lstm_cell(lstm_input, (h, c))

            proj_input = torch.cat([h, context], dim=1)
            mel_frame = self.mel_proj(proj_input)
            stop_logit = self.stop_proj(proj_input)
            stop_prob = torch.sigmoid(stop_logit).item()

            mel_outputs.append(mel_frame)
            alignments.append(weights)

            if stop_prob > stop_threshold:
                break

            # KEY DIFFERENCE from training: feed back our OWN prediction,
            # not a ground-truth frame (there isn't one)
            prev_mel = mel_frame

        mel_outputs = torch.stack(mel_outputs, dim=2)  # (1, n_mels, T_generated)
        alignments = torch.stack(alignments, dim=1)     # (1, T_generated, T_text)
        return mel_outputs, alignments


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, T_text, T_mel, encoder_dim, n_mels = 2, 10, 15, 256, 80

    decoder = Decoder(n_mels=n_mels, encoder_dim=encoder_dim)
    encoder_outputs = torch.randn(batch, T_text, encoder_dim)
    text_mask = torch.zeros(batch, T_text, dtype=torch.bool)
    text_mask[1, 6:] = True
    fake_mel_targets = torch.randn(batch, n_mels, T_mel)

    mel_out, stop_out, alignments = decoder(encoder_outputs, text_mask, fake_mel_targets)
    print(f"Predicted mel shape : {mel_out.shape}   (batch, n_mels, T_mel)")
    print(f"Stop logits shape   : {stop_out.shape}   (batch, T_mel)")
    print(f"Alignments shape    : {alignments.shape} (batch, T_mel, T_text)")
    print()
    print("alignments[b, t, :] is a probability distribution over text positions")
    print("for mel frame t -- this is literally 'which letters is the model")
    print("listening to right now', and we'll visualize it once real training starts.")