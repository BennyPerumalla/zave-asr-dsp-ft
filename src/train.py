# src/train.py
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from src.dataset import SAMPLE_RATE, build_eval_splits, load_fleurs_en_in, load_noise_pools, mix_at_snr
from src.dsp import SpeechFrontEndDSP
from src.evaluate_baselines import compute_detailed_metrics, transcribe_split


class SvarahASRDataset(Dataset):
    """On-the-fly noise augmentation + optional DSP front-end + Whisper feature extraction."""

    def __init__(
        self,
        hf_split,
        processor: WhisperProcessor,
        noise_pool: list[np.ndarray] | None = None,
        dsp: SpeechFrontEndDSP | None = None,
        augment_prob: float = 0.0,
        snr_range: tuple[float, float] = (5.0, 15.0),
        seed: int = 42,
    ):
        self.data = hf_split
        self.processor = processor
        self.noise_pool = noise_pool
        self.dsp = dsp
        self.augment_prob = augment_prob
        self.snr_range = snr_range
        self.seed = seed

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.data[idx]
        wav = np.asarray(row["audio"]["array"], dtype=np.float32)

        # On-the-fly noise mixing for training robustness
        if self.noise_pool and self.augment_prob > 0.0:
            rng = np.random.default_rng(self.seed + idx + np.random.randint(0, 10000))
            if rng.random() < self.augment_prob:
                snr_db = float(rng.uniform(self.snr_range[0], self.snr_range[1]))
                wav = mix_at_snr(wav, self.noise_pool, snr_db=snr_db, rng=rng)

        # Optional deterministic DSP front-end conditioning
        if self.dsp is not None:
            wav = self.dsp.process(wav)

        input_features = self.processor.feature_extractor(
            wav, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features[0]

        labels = self.processor.tokenizer(row["transcription"]).input_ids
        return {"input_features": input_features, "labels": labels}


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["raw", "dsp"], required=True)
    parser.add_argument("--model_id", default="openai/whisper-tiny.en")
    parser.add_argument("--max_steps", type=int, default=800)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_root", default="results/checkpoints")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"=== Starting Arm: {args.mode.upper()} | Model: {args.model_id} | Device: {device} ===")
    processor = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id)

    # Light regularization to avoid overfitting on ~5.3k utterances
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.04
    model.config.use_cache = False
    model.generation_config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None

    normalizer = EnglishTextNormalizer()
    dsp = SpeechFrontEndDSP() if args.mode == "dsp" else None

    splits = load_fleurs_en_in()
    train_noise, test_noise = load_noise_pools()

    train_ds = SvarahASRDataset(
        splits["train"], processor, noise_pool=train_noise, dsp=dsp, augment_prob=0.5, seed=args.seed
    )
    val_ds = SvarahASRDataset(
        splits["validation"], processor, noise_pool=None, dsp=dsp, augment_prob=0.0, seed=args.seed
    )

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

        norm_preds = [normalizer(p) for p in pred_str]
        norm_labels = [normalizer(l) for l in label_str]
        paired = [(l, p) for l, p in zip(norm_labels, norm_preds) if len(l.strip()) > 0]
        clean_labels = [x[0] for x in paired]
        clean_preds = [x[1] for x in paired]

        return {
            "wer": round(jiwer.wer(clean_labels, clean_preds) * 100.0, 2),
            "cer": round(jiwer.cer(clean_labels, clean_preds) * 100.0, 2),
        }

    out_dir = Path(args.output_root) / f"whisper_{args.mode}"
    metrics_dir = Path("results") / args.mode
    metrics_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=int(0.1 * args.max_steps),
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        fp16=torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=128,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    trainer.train()

    # Persist complete step-level training & validation history for plotting
    history_path = metrics_dir / "training_history.json"
    history_path.write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"Saved training history to {history_path}")

    # Evaluate best checkpoint across all 4 locked test splits
    model.eval().to(device)
    eval_splits = build_eval_splits(splits["test"], test_noise, seed=42)
    test_results = {
        "mode": args.mode,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_val_wer": trainer.state.best_metric,
        "splits": {},
        "sample_predictions": {},
    }

    for split_name, samples in eval_splits.items():
        refs, hyps = transcribe_split(samples, processor, model, device, dsp=dsp, batch_size=args.batch_size)
        test_results["splits"][split_name] = compute_detailed_metrics(refs, hyps, normalizer)
        test_results["sample_predictions"][split_name] = [
            {
                "id": samples[j]["id"],
                "reference": normalizer(refs[j]),
                "prediction": normalizer(hyps[j]),
            }
            for j in range(min(10, len(samples)))
        ]

    out_json = metrics_dir / "test_metrics.json"
    out_json.write_text(json.dumps(test_results, indent=2))
    print(f"Saved final test metrics to {out_json}")
    print(json.dumps(test_results["splits"], indent=2))


if __name__ == "__main__":
    main()
