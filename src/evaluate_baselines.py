import json
from pathlib import Path
import jiwer
import numpy as np
import torch
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from src.dataset import build_eval_splits, load_fleurs_en_in, load_noise_pools
from src.dsp import SpeechFrontEndDSP


def compute_detailed_metrics(refs: list[str], hyps: list[str], normalizer: EnglishTextNormalizer) -> dict:
    norm_refs = [normalizer(r) for r in refs]
    norm_hyps = [normalizer(h) for h in hyps]

    # Filter out any empty normalized reference edge cases
    paired = [(r, h) for r, h in zip(norm_refs, norm_hyps) if len(r.strip()) > 0]
    clean_refs = [p[0] for p in paired]
    clean_hyps = [p[1] for p in paired]

    word_out = jiwer.process_words(clean_refs, clean_hyps)
    cer_val = jiwer.cer(clean_refs, clean_hyps)
    total_ref_words = word_out.hits + word_out.substitutions + word_out.deletions

    return {
        "wer": round(word_out.wer * 100.0, 2),
        "cer": round(cer_val * 100.0, 2),
        "sub_rate": round((word_out.substitutions / max(total_ref_words, 1)) * 100.0, 2),
        "ins_rate": round((word_out.insertions / max(total_ref_words, 1)) * 100.0, 2),
        "del_rate": round((word_out.deletions / max(total_ref_words, 1)) * 100.0, 2),
        "substitutions": int(word_out.substitutions),
        "insertions": int(word_out.insertions),
        "deletions": int(word_out.deletions),
        "num_utterances": len(clean_refs),
    }


@torch.inference_mode()
def transcribe_split(
    samples: list[dict],
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    device: str,
    dsp: SpeechFrontEndDSP | None = None,
    batch_size: int = 16,
) -> tuple[list[str], list[str]]:
    refs, hyps = [], []
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        wavs = [dsp.process(item["audio"]) if dsp is not None else item["audio"] for item in batch]
        inputs = processor.feature_extractor(
            wavs,
            sampling_rate=16000,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(device)
        predicted_ids = model.generate(input_features, max_new_tokens=128)
        decoded = processor.batch_decode(predicted_ids, skip_special_tokens=True)

        refs.extend([item["reference"] for item in batch])
        hyps.extend(decoded)
    return refs, hyps


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "openai/whisper-tiny.en"
    print(f"Loading {model_id} on {device}...")

    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id).to(device).eval()
    normalizer = EnglishTextNormalizer()
    dsp = SpeechFrontEndDSP()

    fleurs = load_fleurs_en_in()
    _, test_noise = load_noise_pools()
    eval_splits = build_eval_splits(fleurs["test"], test_noise, seed=42)

    results = {
        "model": model_id,
        "dsp_benchmark": dsp.benchmark_rtf(),
        "arms": {"arm1_zero_shot_raw": {}, "arm2_zero_shot_dsp": {}},
        "sample_predictions": {},
    }

    for split_name, samples in tqdm(eval_splits.items(), desc="Evaluating splits"):
        # Arm 1: Raw audio -> Whisper
        refs, hyps_raw = transcribe_split(samples, processor, model, device, dsp=None)
        results["arms"]["arm1_zero_shot_raw"][split_name] = compute_detailed_metrics(refs, hyps_raw, normalizer)

        # Arm 2: DSP front-end -> Whisper
        _, hyps_dsp = transcribe_split(samples, processor, model, device, dsp=dsp)
        results["arms"]["arm2_zero_shot_dsp"][split_name] = compute_detailed_metrics(refs, hyps_dsp, normalizer)

        # Save first 10 qualitative examples per split
        results["sample_predictions"][split_name] = [
            {
                "id": samples[j]["id"],
                "reference": normalizer(refs[j]),
                "arm1_raw": normalizer(hyps_raw[j]),
                "arm2_dsp": normalizer(hyps_dsp[j]),
            }
            for j in range(min(10, len(samples)))
        ]

    out_path = Path("results/baseline_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved baseline metrics to {out_path}")
    print(json.dumps(results["arms"], indent=2))


if __name__ == "__main__":
    main()
