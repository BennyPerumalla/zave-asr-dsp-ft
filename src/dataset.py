from datasets import Audio, load_dataset
import numpy as np

SAMPLE_RATE = 16000


def load_fleurs_en_in():
    """Loads AI4Bharat Svarah (Indian English) and returns train/validation/test splits."""
    ds = load_dataset("ai4bharat/Svarah", split="test")
    ds = ds.cast_column("audio_filepath", Audio(sampling_rate=SAMPLE_RATE))

    # Normalize column names to match the rest of the pipeline
    ds = ds.rename_column("audio_filepath", "audio")
    ds = ds.rename_column("text", "transcription")

    # Deterministic 80% train / 10% validation / 10% test split
    split_1 = ds.train_test_split(test_size=0.2, seed=42)
    split_2 = split_1["test"].train_test_split(test_size=0.5, seed=42)
    return {
        "train": split_1["train"],
        "validation": split_2["train"],
        "test": split_2["test"],
    }


def load_noise_pools():
    esc = load_dataset("ashraq/esc50", split="train")
    esc = esc.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    train_noise = [row["audio"]["array"].astype(np.float32) for row in esc if row["fold"] in (1, 2, 3, 4)]
    test_noise = [row["audio"]["array"].astype(np.float32) for row in esc if row["fold"] == 5]
    return train_noise, test_noise


def mix_at_snr(
    speech: np.ndarray,
    noise_pool: list[np.ndarray],
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    speech = np.asarray(speech, dtype=np.float32)
    noise_src = noise_pool[int(rng.integers(0, len(noise_pool)))]

    if len(noise_src) < len(speech):
        repeats = int(np.ceil(len(speech) / len(noise_src)))
        noise = np.tile(noise_src, repeats)[: len(speech)]
    else:
        start = int(rng.integers(0, len(noise_src) - len(speech) + 1))
        noise = noise_src[start : start + len(speech)]

    rms_s = np.sqrt(np.mean(speech ** 2) + 1e-12)
    rms_n = np.sqrt(np.mean(noise ** 2) + 1e-12)
    target_rms_n = rms_s / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (target_rms_n / rms_n)

    mixed = speech + scaled_noise
    peak = np.max(np.abs(mixed))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def build_eval_splits(test_ds, test_noise_pool: list[np.ndarray], seed: int = 42) -> dict[str, list[dict]]:
    """
    Returns deterministic evaluation splits:
    - 'clean': original test audio
    - 'noisy_10db', 'noisy_5db', 'noisy_0db': SNR-controlled mixtures
    """
    splits = {"clean": [], "noisy_10db": [], "noisy_5db": [], "noisy_0db": []}
    snr_map = {"noisy_10db": 10.0, "noisy_5db": 5.0, "noisy_0db": 0.0}

    for idx, row in enumerate(test_ds):
        clean_wav = row["audio"]["array"].astype(np.float32)
        ref_text = row["transcription"]
        sample_id = row.get("id", idx)

        splits["clean"].append({"id": sample_id, "audio": clean_wav, "reference": ref_text})

        for split_name, snr_db in snr_map.items():
            rng = np.random.default_rng(seed + idx * 10 + int(snr_db))
            noisy_wav = mix_at_snr(clean_wav, test_noise_pool, snr_db=snr_db, rng=rng)
            splits[split_name].append({"id": sample_id, "audio": noisy_wav, "reference": ref_text})

    return splits
