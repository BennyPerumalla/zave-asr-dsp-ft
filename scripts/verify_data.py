# scripts/verify_data.py
from datasets import Audio, load_dataset

svarah = load_dataset("ai4bharat/Svarah", split="test")
svarah = svarah.cast_column("audio_filepath", Audio(sampling_rate=16000))

esc50 = load_dataset("ashraq/esc50", split="train")
esc50 = esc50.cast_column("audio", Audio(sampling_rate=16000))

print("Svarah columns:", svarah.column_names)
print("Svarah total clips:", len(svarah))
print("Sample transcript:", svarah[0]["text"])
print("Sample audio shape:", svarah[0]["audio_filepath"]["array"].shape)
print("ESC-50 clips:", len(esc50), "| Sample category:", esc50[0]["category"])
