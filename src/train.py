"""
Step 5: The training loop.

This is where the model actually learns. The loop, at a high level:
  for each batch:
    1. forward pass  -> get predicted mel + stop logits
    2. compute loss  -> how wrong were we?
    3. backward pass -> compute gradients (how should each weight change
                         to reduce the loss?)
    4. optimizer step -> actually nudge the weights in that direction

A few things below aren't optional extras -- they're the difference
between "trains" and "diverges into garbage":

  GRADIENT CLIPPING: RNNs (our LSTM cells) are notorious for occasional
  huge gradient spikes that can blow up the weights in one bad step.
  Clipping caps the gradient's total magnitude before the optimizer
  step, which is cheap insurance against a single bad batch wrecking
  hours of training.

  CHECKPOINTING: training will run for hours/days. We periodically save
  the model's weights to disk so a crash (or you just wanting to stop
  and resume later) doesn't lose progress.

  ALIGNMENT PLOTS: remember `alignments` from decoder.py -- which text
  position the model is "looking at" for each audio frame. Plotting it
  as an image is the single best debugging tool for this kind of model.
  A healthy, learning model produces a roughly diagonal line (steadily
  moving left-to-right through the text as audio progresses). A model
  that's stuck, or attending to garbage, shows up immediately as a
  messy or vertical/horizontal-streaked image -- often visible before
  the loss number alone would tell you something's wrong.
"""

import os
import time
import argparse

import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from text_processing import SYMBOLS
from dataset import LJSpeechDataset, collate_fn
from model import TacotronMini, compute_loss


def save_alignment_plot(alignment, path):
    """alignment: (T_mel, T_text) for ONE example, already detached to cpu numpy"""
    plt.figure(figsize=(6, 4))
    plt.imshow(alignment, aspect="auto", origin="lower", cmap="viridis")
    plt.xlabel("Text position")
    plt.ylabel("Mel frame")
    plt.title("Attention alignment")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cpu":
        print("WARNING: training on CPU will be very slow for real-sized data.")
        print("Fine for the smoke-test below; use a GPU for the real run.")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.plot_dir, exist_ok=True)

    full_dataset = LJSpeechDataset(args.csv_path, args.wav_dir)
    # tiny held-out set just to sanity-check the model on UNSEEN sentences later
    val_size = min(50, len(full_dataset) // 20)
    train_size = len(full_dataset) - val_size
    train_set, val_set = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    print(f"Train examples: {len(train_set)}  |  Val examples: {len(val_set)}")

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )

    model = TacotronMini(vocab_size=len(SYMBOLS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch, global_step = 0, 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0

        for i, batch in enumerate(train_loader):
            text = batch["text"].to(device)
            text_lengths = batch["text_lengths"].to(device)
            mel = batch["mel"].to(device)
            mel_lengths = batch["mel_lengths"].to(device)

            mel_out, stop_out, alignments = model(text, text_lengths, mel)
            loss, mel_loss, stop_loss, attn_loss = compute_loss(
                mel_out, stop_out, alignments, mel, mel_lengths, text_lengths
            )

            optimizer.zero_grad()
            loss.backward()
            # this is the gradient clipping mentioned above
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            global_step += 1

            if global_step % args.log_every == 0:
                avg = running_loss / args.log_every
                print(f"epoch {epoch} step {global_step} | loss {avg:.4f} "
                      f"(mel {mel_loss:.4f}, stop {stop_loss:.4f}, attn {attn_loss:.4f})")
                running_loss = 0.0

            if global_step % args.plot_every == 0:
                # save the FIRST example's alignment in this batch, so we can
                # visually track whether attention is learning to move steadily
                align_img = alignments[0, :mel_lengths[0], :text_lengths[0]].detach().cpu().numpy()
                save_alignment_plot(align_img, f"{args.plot_dir}/step{global_step}.png")

        print(f"Epoch {epoch} finished in {time.time()-epoch_start:.1f}s")

        ckpt_path = f"{args.checkpoint_dir}/epoch{epoch}.pt"
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", default="../LJSpeech-1.1/metadata.csv")
    parser.add_argument("--wav_dir", default="../LJSpeech-1.1/wavs")
    parser.add_argument("--checkpoint_dir", default="../checkpoints")
    parser.add_argument("--plot_dir", default="../alignment_plots")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--plot_every", type=int, default=200)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    print(args)  # debug: confirm what settings actually got parsed

    train(args)