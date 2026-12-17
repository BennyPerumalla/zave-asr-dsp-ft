from dataclasses import dataclass
import time
import numpy as np
from scipy.signal import butter, istft, sosfilt, stft


@dataclass
class DSPConfig:
    sample_rate: int = 16000
    hpf_cutoff_hz: float = 80.0
    hpf_order: int = 4
    pre_emphasis: float = 0.90
    n_fft: int = 512          # 32 ms window at 16 kHz
    hop_length: int = 160     # 10 ms hop (matches Whisper's 10 ms frame stride)
    noise_percentile: float = 15.0
    over_subtraction: float = 1.2
    gain_floor_db: float = -18.0
    target_dbfs: float = -20.0
    peak_limit: float = 0.98


class SpeechFrontEndDSP:
    def __init__(self, config: DSPConfig | None = None):
        self.cfg = config or DSPConfig()
        self.sos = butter(
            N=self.cfg.hpf_order,
            Wn=self.cfg.hpf_cutoff_hz,
            btype="highpass",
            fs=self.cfg.sample_rate,
            output="sos",
        )
        self.gain_floor = 10.0 ** (self.cfg.gain_floor_db / 20.0)
        self.target_rms = 10.0 ** (self.cfg.target_dbfs / 20.0)

    def process(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim > 1:
            x = np.mean(x, axis=-1)
        if x.size == 0:
            return x

        # 1. DC offset removal
        x = x - np.mean(x)

        # 2. Causal 4th-order Butterworth HPF (80 Hz)
        x = sosfilt(self.sos, x).astype(np.float32)

        # 3. Mild first-order pre-emphasis
        if self.cfg.pre_emphasis > 0.0 and x.size > 1:
            x = np.append(x[0], x[1:] - self.cfg.pre_emphasis * x[:-1])

        # 4. STFT Wiener noise suppression with gain floor
        x = self._spectral_wiener_denoise(x)

        # 5. RMS loudness normalization (-20 dBFS) + soft peak limiting
        rms = np.sqrt(np.mean(x ** 2) + 1e-12)
        if rms > 1e-6:
            x = x * (self.target_rms / rms)

        # Soft limiter keeps waveform within [-peak_limit, peak_limit]
        x = self.cfg.peak_limit * np.tanh(x / self.cfg.peak_limit)
        return x.astype(np.float32)

    def _spectral_wiener_denoise(self, x: np.ndarray) -> np.ndarray:
        if x.size < self.cfg.n_fft:
            return x

        _, _, Zxx = stft(
            x,
            fs=self.cfg.sample_rate,
            window="hann",
            nperseg=self.cfg.n_fft,
            noverlap=self.cfg.n_fft - self.cfg.hop_length,
            boundary="zeros",
        )
        mag = np.abs(Zxx)
        power = mag ** 2

        # Estimate stationary noise PSD from lowest-energy frames
        frame_energy = np.mean(power, axis=0)
        thresh = np.percentile(frame_energy, self.cfg.noise_percentile)
        noise_frames = power[:, frame_energy <= max(thresh, 1e-12)]
        if noise_frames.shape[1] == 0:
            noise_psd = np.min(power, axis=1, keepdims=True)
        else:
            noise_psd = np.mean(noise_frames, axis=1, keepdims=True)

        # Wiener gain with over-subtraction and floor
        gain = 1.0 - self.cfg.over_subtraction * (noise_psd / (power + 1e-12))
        gain = np.clip(gain, self.gain_floor, 1.0)

        # Light temporal smoothing across adjacent frames to suppress musical noise
        if gain.shape[1] >= 3:
            gain[:, 1:-1] = 0.25 * gain[:, :-2] + 0.50 * gain[:, 1:-1] + 0.25 * gain[:, 2:]

        _, x_clean = istft(
            Zxx * gain,
            fs=self.cfg.sample_rate,
            window="hann",
            nperseg=self.cfg.n_fft,
            noverlap=self.cfg.n_fft - self.cfg.hop_length,
        )
        return x_clean[: x.size]

    def benchmark_rtf(self, duration_sec: float = 5.0, n_runs: int = 100) -> dict:
        rng = np.random.default_rng(42)
        dummy = rng.normal(0.0, 0.05, size=int(duration_sec * self.cfg.sample_rate)).astype(np.float32)
        # Warmup
        for _ in range(5):
            self.process(dummy)

        latencies_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            self.process(dummy)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = float(np.mean(latencies_ms))
        p95_ms = float(np.percentile(latencies_ms, 95))
        rtf = (mean_ms / 1000.0) / duration_sec
        return {
            "utterance_sec": duration_sec,
            "mean_latency_ms": round(mean_ms, 3),
            "p95_latency_ms": round(p95_ms, 3),
            "rtf": round(rtf, 6),
        }
