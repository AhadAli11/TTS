"""
Step 6: Inference -- actually using the trained model.

Pipeline: text -> integers -> encoder -> autoregressive decoder (no
teacher forcing, since there's no ground truth) -> mel spectrogram ->
Griffin-Lim -> waveform -> .wav file you can play.
"""

import argparse

import torch
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from text_processing import text_to_sequence, SYMBOLS
from audio_processing import mel_to_wav, SAMPLE_RATE
from model import TacotronMini


def synthesize(text: str, checkpoint_path: str, output_wav: str, device: str = "cpu",
                max_steps: int = 1000, stop_threshold: float = 0.5, griffin_lim_iters: int = 60):
    device = torch.device(device)

    model = TacotronMini(vocab_size=len(SYMBOLS)).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}, step {ckpt['global_step']}")

    sequence = text_to_sequence(text)
    text_tensor = torch.LongTensor(sequence).unsqueeze(0).to(device)  # (1, T_text)
    print(f"Text: '{text}'  ->  {len(sequence)} tokens")

    mel_out, alignments = model.generate(
        text_tensor, max_steps=max_steps, stop_threshold=stop_threshold
    )
    print(f"Generated mel spectrogram: {mel_out.shape}  "
          f"({mel_out.shape[2]} frames, ~{mel_out.shape[2]*256/SAMPLE_RATE:.2f}s)")

    if mel_out.shape[2] >= max_steps:
        print("WARNING: hit max_steps without a confident stop prediction.")
        print("This usually means the model is undertrained, or the sentence")
        print("is very different from anything it saw in training.")

    mel_np = mel_out.squeeze(0).cpu().numpy()  # (n_mels, T)
    wav = mel_to_wav(mel_np, n_iter=griffin_lim_iters)

    sf.write(output_wav, wav, SAMPLE_RATE)
    print(f"Saved audio to {output_wav}")

    align_np = alignments.squeeze(0).cpu().numpy()  # (T_mel, T_text)
    align_path = output_wav.replace(".wav", "_alignment.png")
    plt.figure(figsize=(6, 4))
    plt.imshow(align_np, aspect="auto", origin="lower", cmap="viridis")
    plt.xlabel("Text position")
    plt.ylabel("Generated mel frame")
    plt.title(f"Inference alignment: '{text[:40]}'")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(align_path, dpi=100)
    plt.close()
    print(f"Saved alignment plot to {align_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Sentence to synthesize")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint")
    parser.add_argument("--output", default="output.wav")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--stop_threshold", type=float, default=0.5)
    parser.add_argument("--griffin_lim_iters", type=int, default=60)
    args = parser.parse_args()

    synthesize(
        text=args.text,
        checkpoint_path=args.checkpoint,
        output_wav=args.output,
        device=args.device,
        max_steps=args.max_steps,
        stop_threshold=args.stop_threshold,
        griffin_lim_iters=args.griffin_lim_iters,
    )