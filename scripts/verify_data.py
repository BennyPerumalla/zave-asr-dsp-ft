from datasets import Audio, load_dataset

fleurs = load_dataset(
    "google/fleurs",
    data_dir="en_in",
    revision="refs/convert/parquet",
)
fleurs = fleurs.cast_column("audio", Audio(sampling_rate=16000))

esc50 = load_dataset("ashraq/esc50", split="train")
esc50 = esc50.cast_column("audio", Audio(sampling_rate=16000))

print("FLEURS en_in splits:", {k: len(v) for k, v in fleurs.items()})
print("Sample transcript:", fleurs["test"][0]["transcription"])
print("Sample audio shape:", fleurs["test"][0]["audio"]["array"].shape)
print("ESC-50 clips:", len(esc50), "| Sample category:", esc50[0]["category"])
