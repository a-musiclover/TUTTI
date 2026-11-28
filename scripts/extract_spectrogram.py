from __future__ import annotations

import argparse
import os
import wave
import warnings
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")

TARGET_SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 160
WINDOW_FN = torch.hann_window
FILE_TYPE = ".wav"

device = None
window = None


def worker_init() -> None:
    global device, window

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window = WINDOW_FN(N_FFT, device=device)


def load_wav_mono(wav_path: str) -> tuple[torch.Tensor, int]:
    with wave.open(wav_path, "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channel_count = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_count = wav_file.getnframes()
        raw_audio = wav_file.readframes(frame_count)

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sample_width}")

    waveform = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32)
    if channel_count > 1:
        waveform = waveform.reshape(-1, channel_count).mean(axis=1)

    return torch.from_numpy(waveform / 32768.0).unsqueeze(0), sample_rate


def resample_waveform(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    if sample_rate == TARGET_SAMPLE_RATE:
        return waveform

    target_length = int(round(waveform.shape[-1] * TARGET_SAMPLE_RATE / sample_rate))
    resampled = torch.nn.functional.interpolate(
        waveform.unsqueeze(0),
        size=target_length,
        mode="linear",
        align_corners=False,
    )
    return resampled.squeeze(0)


def process_single_file(args: tuple[str, str, str]) -> bool:
    src_filepath, input_dir, output_dir = args
    global device, window

    try:
        rel_path = os.path.relpath(src_filepath, input_dir)
        rel_path_no_ext = os.path.splitext(rel_path)[0]
        output_path = os.path.join(output_dir, f"{rel_path_no_ext}.npy")

        if os.path.exists(output_path):
            return True

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        waveform, sample_rate = load_wav_mono(src_filepath)
        waveform = resample_waveform(waveform, sample_rate).to(device)

        spec = torch.stft(
            waveform.squeeze(0),
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            window=window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        ).abs().pow(2.0).unsqueeze(0)
        spec_amp = torch.sqrt(spec.clamp(min=1e-10))
        spec_db = 20 * torch.log10(spec_amp / spec_amp.max())
        log_spec = (spec_db / 80.0) + 1.0

        np.save(output_path, log_spec.squeeze(0).cpu().numpy())
        return True
    except Exception:
        return False


def generate_file_args_audio(input_dir: str, output_dir: str):
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(FILE_TYPE):
                yield (os.path.join(root, file), input_dir, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract log-mel-like spectrograms from WAV files")
    parser.add_argument("--input-dir", required=True, help="Directory containing wav files")
    parser.add_argument("--output-dir", required=True, help="Directory to write npy files")
    parser.add_argument("--workers", type=int, default=4, help="Number of worker processes")
    args = parser.parse_args()

    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)

    args_gen = generate_file_args_audio(input_dir, output_dir)
    successful = 0
    failed = 0

    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=worker_init) as pool:
        results = pool.imap_unordered(process_single_file, args_gen, chunksize=32)
        for result in tqdm(results, desc="Processing Audio"):
            if result:
                successful += 1
            else:
                failed += 1

    print(f"Finished. Success/skip: {successful}, failed: {failed}")


if __name__ == "__main__":
    main()