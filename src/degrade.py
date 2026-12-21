"""Five-dimension acoustic degradation engine and control sample generator."""

from __future__ import annotations

import io
import math
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal


def load_wav_mono(path: str | Path, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load a WAV file as float32 mono array in [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr and len(audio) > 0:
        gcd = math.gcd(sr, target_sr)
        audio = scipy_signal.resample_poly(audio, target_sr // gcd, sr // gcd).astype(np.float32)
        sr = target_sr

    return audio, sr


def save_wav_mono(path: str | Path, audio: np.ndarray, sr: int = 16000) -> Path:
    """Save float32 mono array in [-1.0, 1.0] as 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_path


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def _load_or_generate_noise(
    n_samples: int,
    sr: int,
    noise_dir: Optional[Path],
    rng: np.random.Generator,
) -> np.ndarray:
    if noise_dir and noise_dir.exists():
        wav_files = sorted(noise_dir.glob("*.wav"))
        if wav_files:
            chosen = wav_files[int(rng.integers(0, len(wav_files)))]
            noise, _ = load_wav_mono(chosen, target_sr=sr)
            if len(noise) >= n_samples:
                start = int(rng.integers(0, len(noise) - n_samples + 1))
                return noise[start : start + n_samples]
            reps = int(math.ceil(n_samples / max(len(noise), 1)))
            return np.tile(noise, reps)[:n_samples]

    # Fallback: synthetic pink-like broadband noise when data/noise has no files
    white = rng.standard_normal(n_samples).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    pink = scipy_signal.lfilter(b, a, white).astype(np.float32)
    return pink / max(np.max(np.abs(pink)), 1e-6) * 0.25


def apply_noise(
    audio: np.ndarray,
    sr: int,
    snr_db: float,
    noise_dir: Optional[Path] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Mix background noise at a target Signal-to-Noise Ratio (dB)."""
    rng = rng or np.random.default_rng(42)
    noise = _load_or_generate_noise(len(audio), sr, noise_dir, rng)
    sig_rms = _rms(audio)
    noise_rms = _rms(noise)
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (target_noise_rms / noise_rms)
    return np.clip(audio + scaled_noise, -1.0, 1.0).astype(np.float32)


def _synthesize_rir(rt60_sec: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    n_rir = max(int(rt60_sec * sr), 64)
    t = np.arange(n_rir, dtype=np.float32) / sr
    decay = np.exp(-6.907755278982137 * t / max(rt60_sec, 1e-3))
    rir = rng.standard_normal(n_rir).astype(np.float32) * decay
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir ** 2) + 1e-12)
    return rir


def apply_reverb(
    audio: np.ndarray,
    sr: int,
    rt60_sec: float,
    rir_dir: Optional[Path] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply room impulse response (RIR) convolution matching target RT60."""
    rng = rng or np.random.default_rng(42)
    rir: Optional[np.ndarray] = None
    if rir_dir and rir_dir.exists():
        candidates = sorted(rir_dir.glob(f"*{rt60_sec}*.wav")) or sorted(rir_dir.glob("*.wav"))
        if candidates:
            rir, _ = load_wav_mono(candidates[0], target_sr=sr)
            rir = rir / max(np.sqrt(np.sum(rir ** 2)), 1e-6)
    if rir is None:
        rir = _synthesize_rir(rt60_sec, sr, rng)

    wet = scipy_signal.fftconvolve(audio, rir, mode="full")[: len(audio)].astype(np.float32)
    peak = float(np.max(np.abs(wet)))
    if peak > 1.0:
        wet = wet / peak * 0.98
    return wet


def apply_speed(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """Pitch-preserving time stretch (rate > 1.0 speeds up, < 1.0 slows down)."""
    if abs(rate - 1.0) < 1e-6 or len(audio) == 0:
        return audio.astype(np.float32)
    try:
        import librosa

        try:
            stretched = librosa.effects.time_stretch(audio.astype(np.float32), rate=rate)
        except Exception:
            # Guard against librosa phase_vocoder floating-point boundary on exact frame multiples
            target_len = max(1, int(round(len(audio) / rate)))
            padded = np.pad(audio.astype(np.float32), (0, 512))
            stretched = librosa.effects.time_stretch(padded, rate=rate)[:target_len]
        return np.clip(stretched, -1.0, 1.0).astype(np.float32)
    except ImportError:
        # Fallback STFT phase vocoder via scipy if librosa is unavailable
        n_fft = 512
        hop = 128
        _, _, zxx = scipy_signal.stft(audio, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        n_frames = zxx.shape[1]
        time_steps = np.arange(0, n_frames - 1, rate)
        phase_acc = np.angle(zxx[:, 0])
        mag_out = []
        phase_out = []
        dphi = 2 * np.pi * hop * np.arange(zxx.shape[0]) / n_fft
        for step in time_steps:
            idx = int(step)
            frac = step - idx
            mag = (1 - frac) * np.abs(zxx[:, idx]) + frac * np.abs(zxx[:, idx + 1])
            dp = np.angle(zxx[:, idx + 1]) - np.angle(zxx[:, idx]) - dphi
            dp = np.mod(dp + np.pi, 2 * np.pi) - np.pi
            phase_acc = phase_acc + dphi + dp
            mag_out.append(mag)
            phase_out.append(phase_acc.copy())
        z_out = np.asarray(mag_out).T * np.exp(1j * np.asarray(phase_out).T)
        _, out = scipy_signal.istft(z_out, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def apply_codec(
    audio: np.ndarray,
    sr: int,
    target_sr: int = 8000,
    bitrate_kbps: int = 16,
) -> np.ndarray:
    """Narrowband 8kHz downsample + low-bitrate secondary compression simulation."""
    if len(audio) == 0:
        return audio.astype(np.float32)

    gcd = math.gcd(sr, target_sr)
    narrow = scipy_signal.resample_poly(audio, target_sr // gcd, sr // gcd).astype(np.float32)

    # Attempt real lossy codec roundtrip via PyAV (MP2/MP3) when available
    encoded_decoded: Optional[np.ndarray] = None
    try:
        import av

        buf = io.BytesIO()
        with av.open(buf, mode="w", format="mp3") as out_container:
            stream = out_container.add_stream("mp3", rate=target_sr)
            stream.bit_rate = int(bitrate_kbps * 1000)
            stream.layout = "mono"
            pcm = (np.clip(narrow, -1.0, 1.0) * 32767.0).astype(np.int16).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
            frame.sample_rate = target_sr
            for pkt in stream.encode(frame):
                out_container.mux(pkt)
            for pkt in stream.encode(None):
                out_container.mux(pkt)

        buf.seek(0)
        with av.open(buf, mode="r", format="mp3") as in_container:
            chunks = []
            for frame in in_container.decode(audio=0):
                arr = frame.to_ndarray().reshape(-1)
                if np.issubdtype(arr.dtype, np.integer):
                    arr = arr.astype(np.float32) / 32768.0
                else:
                    arr = arr.astype(np.float32)
                chunks.append(arr)
            if chunks:
                encoded_decoded = np.concatenate(chunks)
    except Exception:
        encoded_decoded = None

    if encoded_decoded is None:
        # Mu-law 8-bit telephony quantization fallback
        mu = 255.0
        companded = np.sign(narrow) * np.log1p(mu * np.abs(narrow)) / np.log1p(mu)
        levels = 2 ** max(4, min(8, bitrate_kbps // 2))
        quantized = np.round(companded * levels) / levels
        encoded_decoded = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)

    restored = scipy_signal.resample_poly(encoded_decoded, sr // gcd, target_sr // gcd).astype(
        np.float32
    )
    return np.clip(restored[: len(audio)], -1.0, 1.0)


def apply_gain(audio: np.ndarray, gain_db: float) -> np.ndarray:
    """Apply gain in dB and hard-clip at [-1.0, 1.0] to simulate quiet or clipped audio."""
    factor = 10.0 ** (gain_db / 20.0)
    return np.clip(audio * factor, -1.0, 1.0).astype(np.float32)


def generate_control(
    control_type: str,
    sr: int = 16000,
    duration_sec: float = 3.0,
    noise_dir: Optional[Path] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate speech-free control audio ('silence' or 'noise_only') for hallucination checks."""
    rng = rng or np.random.default_rng(42)
    n_samples = int(duration_sec * sr)
    if control_type == "silence":
        return np.zeros(n_samples, dtype=np.float32)
    if control_type == "noise_only":
        return np.clip(_load_or_generate_noise(n_samples, sr, noise_dir, rng), -1.0, 1.0).astype(
            np.float32
        )
    raise ValueError(f"Unknown control_type: {control_type}")


def degrade_audio(
    audio: np.ndarray,
    sr: int,
    condition_type: str,
    intensity: str | float,
    cfg: Dict,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Dispatch single-factor degradation or control generation."""
    rng = rng or np.random.default_rng(cfg.get("random_seed", 42))
    deg_cfg = cfg.get("degradations", {})

    if condition_type == "clean":
        return audio.astype(np.float32)
    if condition_type == "noise":
        noise_dir = Path(deg_cfg.get("noise", {}).get("noise_dir", "data/noise"))
        return apply_noise(audio, sr, float(intensity), noise_dir=noise_dir, rng=rng)
    if condition_type == "reverb":
        rir_dir = Path(deg_cfg.get("reverb", {}).get("rir_dir", "data/rir"))
        return apply_reverb(audio, sr, float(intensity), rir_dir=rir_dir, rng=rng)
    if condition_type == "speed":
        return apply_speed(audio, sr, float(intensity))
    if condition_type == "codec":
        codec_cfg = deg_cfg.get("codec", {})
        target_sr = int(codec_cfg.get("target_sample_rate", 8000))
        return apply_codec(audio, sr, target_sr=target_sr, bitrate_kbps=int(float(intensity)))
    if condition_type == "gain":
        return apply_gain(audio, float(intensity))
    if condition_type == "control":
        noise_dir = Path(deg_cfg.get("noise", {}).get("noise_dir", "data/noise"))
        dur = float(deg_cfg.get("control", {}).get("duration_sec", 3.0))
        return generate_control(str(intensity), sr=sr, duration_sec=dur, noise_dir=noise_dir, rng=rng)
    raise ValueError(f"Unsupported condition_type: {condition_type}")
