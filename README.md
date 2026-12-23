# Multimodal Task 1: VRSBench Image Captioning

Fine-tuning a ladder of vision-language models for remote-sensing image captioning on the
[VRSBench](https://arxiv.org/abs/2406.12384) benchmark, evaluated with the benchmark's
BERT-BLEU4 metric on the official validation split. Every notebook in this repository is a
self-contained Kaggle pipeline: data loading, training, evaluation, and metric reporting in
one place.

**Headline result:** Qwen3-VL-8B with QLoRA fine-tuning reached **BERT-BLEU4 0.6851** on the
50-sample official validation eval, up from **0.3236** for the same model zero-shot
(**+111.7% relative**), with average caption length landing at 52.2 words against the
54-word reference median.

## The Task

Generate a single detailed caption (~53 words, the VRSBench median) for each remote-sensing
image. The VRSBench captioning split provides ~20,262 training caption pairs and an official
validation caption file (`VRSBench_EVAL_Cap.json`) covering 9,350 images. Train and evaluation
image ids are checked for overlap in every notebook that touches the official validation split.

## Evaluation Metric

The headline metric is **BERT-BLEU4**, computed as:

```
BERT-BLEU4 = LP * exp( (1/4) * sum_{n=1..4} log P_n )

P_n  = (1/|R_n|) * sum over reference n-grams r of  max over candidate n-grams c of cos(E(c), E(r))
LP   = exp( -0.5 * |L_c - L_r| / L_r )
```

where n-gram vectors `E()` come from token-level `bert-base-uncased` contextual embeddings
(the headline variant) or phrase-level `all-MiniLM-L6-v2` embeddings (the secondary variant),
and `L_c`, `L_r` are candidate/reference word counts. The length penalty term makes caption
length control a first-class part of the optimization problem, which shapes most of the design
decisions in these notebooks. BLEU-1..4, METEOR, ROUGE-L, and CIDEr are reported alongside.

## Repository Layout

| Folder | Notebooks | Approach |
|---|---|---|
| `BLIP BASE MODEL/` | `vrsbench-baseline-model.ipynb`, `vrsbench-clip-v1-imp.ipynb`, `vrsbench-clip-v3-imp.ipynb` | Salesforce/blip-image-captioning-base fine-tuned with the vision encoder frozen (last 2 blocks unfrozen); the `-clip-` variants add an Optuna learning-rate search and an official 900-image validation subset eval |
| `MOONDREAM 2 MODEL FINETUNED/` | `vrsbench-moondream-2-all-in.ipynb`, `MOONDREAM2 0.59.ipynb` | Moondream2 (2B) LoRA fine-tune of the Phi-style text decoder with the vision encoder frozen, plus a length-penalty loss |
| `PALI GEMMA MODEL FINETUNED/` | `pali-gemma-vrsbench-all-in.ipynb` | PaliGemma2-3B-pt-448 LoRA fine-tune following the official smol-vision reference script settings |
| `QWEN MODEL FINETUNED/` | `multimodal-task1-qwen3-v1-qlora.ipynb`, `qwen-sota.ipynb`, `vrsbench-qwen7b-sft-metricaware.ipynb` | Qwen3-VL-4B, Qwen3-VL-8B, and Qwen2.5-VL-7B (all 4-bit) QLoRA fine-tuning with Unsloth; the 8B notebook is the full-budget SOTA attempt |
| `SMOL2 VLM FINETUNED/` | `vrsbench-smol.ipynb`, `vrsbench-smol-vlm-all-in.ipynb` | SmolVLM2-2.2B-Instruct LoRA fine-tune with metric-aware prompting and a length-penalty loss |

## Results

All numbers below are the executed outputs of the notebooks in this repository.

### Main comparison (BERT-BLEU4)

| Model | Training | Eval set | BERT-BLEU4 |
|---|---|---|---|
| BLIP base (baseline notebook) | 8 epochs, LR 2e-5 | 1,000-image held-out split | 0.5654 |
| BLIP base + Optuna LR search (v1) | 8 epochs | held-out split / 900-image official subset | 0.5750 / 0.5630 |
| BLIP base + Optuna LR search (v3) | 16 epochs | held-out split / 900-image official subset | 0.5717 / 0.5604 |
| Moondream2 + LoRA (9h, len-penalty 0.06) | full train set | 50-image official val | 0.5810 |
| Moondream2 + LoRA (8h, len-penalty 0.02, best-checkpoint selection) | full train set | 50-image official val | **0.5865** (best ckpt) vs 0.5704 (last ckpt) |
| PaliGemma2-3B + LoRA | full train set, 9h | 50-image official val | 0.5683 |
| Qwen3-VL-4B QLoRA (v1) | 5K subset, 1 epoch | 50-image val | 0.4073 |
| Qwen3-VL-8B QLoRA, zero-shot | - | 50 fixed official val samples | 0.3236 |
| **Qwen3-VL-8B QLoRA, fine-tuned (greedy)** | 20,262 pairs, 8h budget | 50 fixed official val samples | **0.6851** |
| Qwen2.5-VL-7B QLoRA SFT | 2.5K subset, 2 epochs | 30-image official val | 0.4364 |
| SmolVLM2-2.2B LoRA (3.5K subset) | 4-5h | 50-image official val | 0.4908 |
| SmolVLM2-2.2B LoRA (full train set) | 9h | 50-image official val | 0.5107 |

### Full metric suite of the best run per family

| Model | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg words | BERT-BLEU4 |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B QLoRA (greedy) | - | - | - | - | - | 52.2 | 0.6851 |
| Moondream2 + LoRA (best ckpt) | 0.351 | 0.079 | 0.286 | 0.365 | 0.313 | 41.0 | 0.5865 |
| BLIP base (v1, best epoch) | 0.356 | 0.080 | 0.324 | 0.349 | 0.128 | 62.7 | 0.5750 |
| PaliGemma2-3B + LoRA | 0.320 | 0.077 | 0.282 | 0.333 | 0.207 | 41.5 | 0.5683 |
| SmolVLM2-2.2B LoRA (full) | 0.228 | 0.026 | 0.207 | 0.205 | 0.096 | 58.0 | 0.5107 |
| Qwen2.5-VL-7B QLoRA SFT | 0.116 | 0.014 | 0.142 | 0.129 | 0.062 | 64.8 | 0.4364 |

### Zero-shot vs fine-tuned (Qwen3-VL-8B, 50 fixed samples)

| Setting | BERT-BLEU4 | LP | Avg words (pred/ref) | Decoding |
|---|---|---|---|---|
| Zero-shot | 0.3236 +/- 0.125 | 0.449 | 136.7 / 54.0 | greedy |
| Fine-tuned | **0.6851** +/- 0.075 | 0.863 | 52.2 / 54.0 | greedy |
| Fine-tuned | 0.6708 +/- 0.090 | 0.844 | 53.3 / 54.0 | beam 3 |
| Fine-tuned | 0.6770 +/- 0.099 | 0.853 | 58.8 / 54.0 | greedy, rep-pen 1.05 |

## What Mattered

1. **Length control drives the metric.** BERT-BLEU4's length penalty crushed the zero-shot
   baseline (average 136.7 words, LP 0.449). Fine-tuning that landed near the 53-word median
   (52.2 words, LP 0.863) accounted for most of the gain. Runs that stayed long
   (Qwen3-VL-4B v1 at 101.5 words) scored poorly regardless of model size.
2. **Metric-aware prompting.** Prompts state the ~53-word target explicitly; where the model
   supports image few-shot, two example captions of that length anchor it.
3. **Length-penalty auxiliary loss.** An explicit squared-deviation penalty on answer token
   count (weights 0.02-0.06) pulls generated caption length toward the median as a smooth
   gradient signal instead of hard truncation.
4. **Best-checkpoint selection beats last-checkpoint.** In the 8h Moondream2 run, periodic
   30-minute quick evals found the best adapter at 150 minutes (quick BERT-BLEU4 0.6141);
   the selected checkpoint scored 0.5865 on the official eval vs 0.5704 for the final state.
5. **Instruction-tuned VLMs + QLoRA win at full budget.** The 8B Qwen3-VL run with 4-bit
   NF4 base weights and LoRA on vision, attention, and MLP reached 0.6851, matching the
   0.6841 reference SFT number reported for Qwen2.5-VL-7B in the hackathon's GeoNLI report.
6. **Greedy decoding held up** against beam search and repetition-penalty variants on the
   same 50 samples.

## Running the Notebooks

Each notebook is self-contained for a Kaggle GPU session (T4/P100 or better):

1. Attach the VRSBench dataset (Kaggle: `ayaanmustafa/vrs-bench`, or Hugging Face:
   `xiang709/VRSBench`) as an input.
2. Open a notebook and run it top to bottom. Installs, downloads, training, evaluation,
   and metric reporting all happen in-session.
3. Qwen notebooks need a Hugging Face token with gated-model access; PaliGemma 2 is also
   gated and reads the token from Kaggle secrets.
4. Training is wall-clock capped (4.5-9h depending on the notebook) so each run fills the
   available session; the Qwen3-VL-8B notebook additionally checkpoints and resumes with
   budget accounting if the session dies.

Fine-tuned adapters and predictions are written to `/kaggle/working/`.

## Report

The full write-up in IEEE format is in [`report/`](report/) (`report.tex`, compiled
`report.pdf`).

## References

- X. Li, J. Ding, and M. Elhoseiny, "VRSBench: A Versatile Vision-Language Benchmark
  Dataset for Remote Sensing Image Understanding," *arXiv:2406.12384*, 2024.
- J. Li et al., "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language
  Understanding and Generation," *ICCV*, 2022.
- E. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," *ICLR*, 2022.
- T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," *NeurIPS*, 2023.
- L. Beyer et al., "PaliGemma 2: A Versatile Family of Lightweight VLMs for Transfer,"
  *arXiv:2412.03555*, 2024.
- Qwen Team, "Qwen2.5-VL Technical Report," *arXiv:2502.13923*, 2025.
