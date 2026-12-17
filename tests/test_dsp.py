import json
import numpy as np
from src.dsp import SpeechFrontEndDSP


def test_dsp_chain():
    dsp = SpeechFrontEndDSP()
    sr = 16000
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)

    # Synthetic speech-like tone (440 Hz) + 50 Hz AC hum + DC offset + white noise
    rng = np.random.default_rng(0)
    speech = 0.05 * np.sin(2 * np.pi * 440.0 * t)
    hum = 0.08 * np.sin(2 * np.pi * 50.0 * t)
    noise = rng.normal(0.0, 0.015, size=t.shape).astype(np.float32)
    raw = (speech + hum + noise + 0.15).astype(np.float32)

    out = dsp.process(raw)

    assert out.shape == raw.shape, "Output length mismatch"
    assert not np.isnan(out).any(), "NaNs detected in DSP output"
    assert abs(np.mean(out)) < 1e-3, f"DC offset not removed: {np.mean(out)}"
    assert np.max(np.abs(out)) <= 0.98 + 1e-5, f"Peak exceeded limit: {np.max(np.abs(out))}"

    bench = dsp.benchmark_rtf(duration_sec=5.0, n_runs=100)
    print("DSP Unit Tests Passed! Latency benchmark:")
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    test_dsp_chain()
