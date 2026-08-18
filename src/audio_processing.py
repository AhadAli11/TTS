"""
Step 2: Audio processing.

The model doesn't predict raw audio samples directly (22050 numbers per
second is too much for a network to reason about token-by-token). Instead
it predicts a MEL SPECTROGRAM: a compact 2D picture of "how much energy is
in each frequency band, at each point in time." This is the same
representation your ear roughly uses -- more resolution at low frequencies
(where speech lives) and less at high ones.

Pipeline: waveform -> STFT -> power spectrogram -> mel spectrogram

We build every stage by hand with numpy so you can see exactly what's
happening, instead of calling one library function.
"""

import numpy as np

# --- Audio constants -------------------------------------------------
# These specific numbers are standard choices for speech at LJ Speech's
# native sample rate. Changing them changes the "resolution" trade-off
# between time and frequency.
SAMPLE_RATE = 22050
N_FFT = 1024          # how many samples go into each FFT (frequency resolution)
HOP_LENGTH = 256       # samples between successive frames (time resolution)
WIN_LENGTH = 1024      # actual window size (often == N_FFT)
N_MELS = 80            # number of mel frequency bands (standard for TTS)
F_MIN = 0
F_MAX = SAMPLE_RATE // 2


def stft(wav: np.ndarray) -> np.ndarray:
    """Short-Time Fourier Transform, done manually.

    The core idea: a full-song FFT would tell you *which frequencies
    exist* but not *when*. So instead we slide a small window across the
    audio, take an FFT of just that window, and stack the results. Each
    column of the output is "the frequency content around this instant."
    """
    window = np.hanning(WIN_LENGTH)
    # pad so the first and last frames are centered on real audio
    pad = N_FFT // 2
    wav = np.pad(wav, pad, mode="reflect")

    n_frames = 1 + (len(wav) - N_FFT) // HOP_LENGTH
    stft_matrix = np.empty((N_FFT // 2 + 1, n_frames), dtype=np.complex64)

    for i in range(n_frames):
        start = i * HOP_LENGTH
        frame = wav[start:start + N_FFT] * window
        spectrum = np.fft.rfft(frame)  # rfft: audio is real-valued, so we
                                        # only need the non-redundant half
        stft_matrix[:, i] = spectrum

    return stft_matrix  # shape: (n_fft/2 + 1, n_frames), complex


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """The mel scale approximates human pitch perception: we're very
    sensitive to differences at low frequencies (100Hz vs 200Hz sounds
    like a big jump) and much less sensitive at high ones (5000Hz vs
    5100Hz sounds almost identical). This formula compresses the linear
    Hz axis to match that perception."""
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700 * (10 ** (mel / 2595) - 1)


def build_mel_filterbank() -> np.ndarray:
    """Builds N_MELS overlapping triangular filters spaced evenly on the
    mel scale, then converts their center points back to linear Hz/FFT-bin
    positions. Multiplying a power spectrogram by this matrix collapses
    ~513 raw frequency bins down to 80 perceptually-meaningful bands."""
    mel_min, mel_max = hz_to_mel(F_MIN), hz_to_mel(F_MAX)
    mel_points = np.linspace(mel_min, mel_max, N_MELS + 2)  # +2 for the edges of each triangle
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((N_FFT + 1) * hz_points / SAMPLE_RATE).astype(int)

    n_bins = N_FFT // 2 + 1
    filterbank = np.zeros((N_MELS, n_bins))

    for m in range(1, N_MELS + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        # rising edge of the triangle
        for k in range(left, center):
            if center != left:
                filterbank[m - 1, k] = (k - left) / (center - left)
        # falling edge of the triangle
        for k in range(center, right):
            if right != center:
                filterbank[m - 1, k] = (right - k) / (right - center)

    return filterbank  # shape: (N_MELS, n_bins)


_MEL_FILTERBANK = build_mel_filterbank()


def wav_to_mel(wav: np.ndarray) -> np.ndarray:
    """The full pipeline: waveform -> log-mel spectrogram, shape (N_MELS, T)."""
    spectrum = stft(wav)
    power = np.abs(spectrum) ** 2                     # complex -> energy
    mel = _MEL_FILTERBANK @ power                       # (N_MELS, n_bins) @ (n_bins, T)
    log_mel = np.log(np.clip(mel, a_min=1e-5, a_max=None))  # log compresses the huge
                                                              # dynamic range of audio energy
    return log_mel


# --- Griffin-Lim vocoder: mel spectrogram -> waveform ------------------
#
# The problem: wav_to_mel() above THROWS AWAY information on purpose --
# it keeps only the magnitude of each frequency (how loud), and drops
# the phase (the precise timing/alignment of each frequency's wave).
# That's fine for a training TARGET (phase barely matters for what we
# perceive as "correct pronunciation"), but to turn a mel spectrogram
# back into a real waveform, we need SOME phase to work with, even
# though we don't have the real one anymore.
#
# Griffin-Lim's trick: start with a random guess at the phase, then
# repeatedly alternate between "go to the time domain and back" and
# "reset the magnitude to what we actually want, keep the phase we
# just computed." Each round makes the phase a bit more self-consistent
# with the target magnitude. After enough iterations, the result sounds
# reasonably natural -- robotic and slightly buzzy compared to a trained
# neural vocoder, but it requires NO extra training and works today.
# This is exactly why it's the standard first vocoder to wire up.

_MEL_PINV = np.linalg.pinv(_MEL_FILTERBANK)  # (n_bins, N_MELS), approx inverse of the mel filterbank


def istft(stft_matrix: np.ndarray, length: int) -> np.ndarray:
    """Inverse of stft(): turns a complex spectrogram back into a
    waveform via overlap-add (the standard inverse-STFT technique --
    each frame's inverse-FFT is windowed again and added into its
    correct time position, overlapping with its neighbors)."""
    window = np.hanning(WIN_LENGTH)
    n_frames = stft_matrix.shape[1]
    expected_len = (n_frames - 1) * HOP_LENGTH + N_FFT

    wav = np.zeros(expected_len)
    window_sum = np.zeros(expected_len)  # tracks total window overlap, for normalization

    for i in range(n_frames):
        frame = np.fft.irfft(stft_matrix[:, i], n=N_FFT) * window
        start = i * HOP_LENGTH
        wav[start:start + N_FFT] += frame
        window_sum[start:start + N_FFT] += window ** 2

    # normalize by how much the windows overlapped, avoiding division by ~0
    nonzero = window_sum > 1e-8
    wav[nonzero] /= window_sum[nonzero]

    pad = N_FFT // 2
    wav = wav[pad:pad + length] if length else wav[pad:-pad]
    return wav


def griffin_lim(magnitude: np.ndarray, n_iter: int = 60) -> np.ndarray:
    """magnitude: (n_bins, T) linear-scale spectrogram magnitude (NOT mel,
    NOT log). Returns a waveform via iterative phase estimation."""
    n_frames = magnitude.shape[1]
    approx_len = (n_frames - 1) * HOP_LENGTH  # rough target length for intermediate steps

    # start with random phase
    angles = np.exp(2j * np.pi * np.random.rand(*magnitude.shape))
    spectrum = magnitude * angles

    for _ in range(n_iter):
        wav = istft(spectrum, length=approx_len)
        spectrum = stft(wav)
        # keep the phase we just computed, but reset the magnitude back
        # to the one we actually want -- this is the core Griffin-Lim step
        phase = spectrum / (np.abs(spectrum) + 1e-8)
        spectrum = magnitude * phase

    return istft(spectrum, length=approx_len)


def mel_to_wav(log_mel: np.ndarray, n_iter: int = 60) -> np.ndarray:
    """The full inverse pipeline: log-mel spectrogram -> waveform.
    log_mel: (N_MELS, T), same format wav_to_mel() produces.
    """
    mel = np.exp(log_mel)                          # undo the log
    linear_mag = _MEL_PINV @ mel                     # approx undo the mel filterbank
    linear_mag = np.clip(linear_mag, a_min=0, a_max=None)  # magnitudes can't be negative
    wav = griffin_lim(linear_mag, n_iter=n_iter)
    return wav.astype(np.float32)


if __name__ == "__main__":
    # Sanity check with a synthetic tone, since we don't have LJ Speech
    # downloaded in this sandbox. Run this same script on a real .wav
    # from your dataset once you're in VS Code -- the shapes and logic
    # are identical.
    duration = 2.0
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    # a 220Hz tone with a bit of a higher harmonic, roughly like a vowel
    wav = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 440 * t)
    wav = wav.astype(np.float32)

    mel = wav_to_mel(wav)
    print(f"Input waveform shape : {wav.shape}  ({duration}s at {SAMPLE_RATE}Hz)")
    print(f"Mel spectrogram shape: {mel.shape}  (N_MELS={N_MELS}, time_frames={mel.shape[1]})")
    print(f"Mel value range      : [{mel.min():.2f}, {mel.max():.2f}]")
    expected_frames = 1 + len(wav) // HOP_LENGTH
    print(f"Expected time_frames ~ len(wav)/hop = {expected_frames}")