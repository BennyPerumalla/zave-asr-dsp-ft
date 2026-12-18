import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

base = json.loads((RESULTS / "baseline_metrics.json").read_text())
raw_test = json.loads((RESULTS / "raw/test_metrics.json").read_text())
dsp_test = json.loads((RESULTS / "dsp/test_metrics.json").read_text())
raw_hist = json.loads((RESULTS / "raw/training_history.json").read_text())["eval_history"]
dsp_hist = json.loads((RESULTS / "dsp/training_history.json").read_text())["eval_history"]

splits = ["clean", "noisy_10db", "noisy_5db", "noisy_0db"]
labels = ["Clean", "10 dB", "5 dB", "0 dB"]

# 1. WER across SNR (2x2 Arms)
arms = {
    "Arm 1: Zero-Shot Raw": ([base["arm1_zero_shot_raw"][s]["wer"] for s in splits], "#64748b", "--", "o"),
    "Arm 2: Zero-Shot DSP": ([base["arm2_zero_shot_dsp"][s]["wer"] for s in splits], "#ef4444", "--", "s"),
    "Arm 3: Fine-Tuned Raw": ([raw_test[s]["wer"] for s in splits], "#2563eb", "-", "o"),
    "Arm 4: Fine-Tuned DSP": ([dsp_test[s]["wer"] for s in splits], "#10b981", "-", "s"),
}

plt.figure(figsize=(8.5, 5))
x = np.arange(len(splits))
for name, (vals, color, ls, marker) in arms.items():
    plt.plot(x, vals, label=name, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=7)
    for xi, yi in zip(x, vals):
        plt.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=color)

plt.xticks(x, labels)
plt.ylabel("Word Error Rate (%) — Lower is Better")
plt.xlabel("Acoustic Condition (SNR)")
plt.title("Whisper-tiny.en WER Across SNR: Raw vs. DSP (Zero-Shot vs. Fine-Tuned)")
plt.grid(axis="y", linestyle=":", alpha=0.6)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIGURES / "wer_across_snr.png", dpi=200)
plt.close()

# 2. Validation Convergence (eval_wer & eval_loss)
steps = [e["step"] for e in raw_hist]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

axes[0].plot(steps, [float(e["eval_wer"]) for e in raw_hist], "-o", label="Arm 3: Raw", color="#2563eb", linewidth=2)
axes[0].plot(steps, [float(e["eval_wer"]) for e in dsp_hist], "-s", label="Arm 4: DSP", color="#10b981", linewidth=2)
axes[0].set_title("Validation WER Convergence")
axes[0].set_xlabel("Training Step")
axes[0].set_ylabel("Validation WER (%)")
axes[0].grid(True, linestyle=":", alpha=0.6)
axes[0].legend(frameon=False)

axes[1].plot(steps, [float(e["eval_loss"]) for e in raw_hist], "-o", label="Arm 3: Raw", color="#2563eb", linewidth=2)
axes[1].plot(steps, [float(e["eval_loss"]) for e in dsp_hist], "-s", label="Arm 4: DSP", color="#10b981", linewidth=2)
axes[1].set_title("Validation Loss Convergence")
axes[1].set_xlabel("Training Step")
axes[1].set_ylabel("Loss")
axes[1].grid(True, linestyle=":", alpha=0.6)
axes[1].legend(frameon=False)

plt.tight_layout()
plt.savefig(FIGURES / "val_convergence.png", dpi=200)
plt.close()

# 3. Error Breakdown at 0 dB (Sub / Ins / Del counts)
arm_names = ["ZS Raw\n(Arm 1)", "ZS DSP\n(Arm 2)", "FT Raw\n(Arm 3)", "FT DSP\n(Arm 4)"]
arm_dicts = [
    base["arm1_zero_shot_raw"]["noisy_0db"],
    base["arm2_zero_shot_dsp"]["noisy_0db"],
    raw_test["noisy_0db"],
    dsp_test["noisy_0db"],
]
subs = np.array([d["substitutions"] for d in arm_dicts])
inss = np.array([d["insertions"] for d in arm_dicts])
dels = np.array([d["deletions"] for d in arm_dicts])

fig, ax = plt.subplots(figsize=(7.5, 4.8))
xb = np.arange(len(arm_names))
ax.bar(xb, subs, label="Substitutions", color="#3b82f6")
ax.bar(xb, inss, bottom=subs, label="Insertions", color="#f59e0b")
ax.bar(xb, dels, bottom=subs + inss, label="Deletions", color="#ef4444")
for i, total in enumerate(subs + inss + dels):
    ax.text(i, total + 70, f"{total:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_xticks(xb)
ax.set_xticklabels(arm_names)
ax.set_ylabel("Total Error Count (666 Utterances)")
ax.set_title("Error Type Decomposition at 0 dB SNR")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIGURES / "error_breakdown_0db.png", dpi=200)
plt.close()

print("Saved 3 figures to results/figures/")
