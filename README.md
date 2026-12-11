# sdft-small

**Can a 0.5B model learn tool use without forgetting what it already knew?**
A small-scale reproduction of Self-Distillation Fine-Tuning (SDFT) on a free 16 GB T4 GPU.

> Status: spec (11 Dec 2026). Results will be added here as they come in.

## Question

When we teach Qwen2.5-0.5B-Instruct a new skill (calling tools), does SDFT lose less general ability than plain supervised fine-tuning (SFT), and how much of the new skill does each method learn?

The SDFT paper ([Shenfeld et al., 2026](https://arxiv.org/abs/2601.19897)) tested 3B–14B models. SDFT forgot far less than SFT, but at 3B it learned the new skill *less* well than SFT, and 0.5B was not tested. So a negative result is likely here, and it is still worth measuring: does the forgetting advantage hold at small scale?

## Setup

| Item | Choice |
|---|---|
| Model | Qwen2.5-0.5B-Instruct + LoRA (r=16, alpha 32, all linear layers) |
| Precision | fp32 weights, fp16 autocast (T4 has no bf16) |
| New skill | Tool use: the ToolAlpaca-based data shipped with the [official SDFT code](https://github.com/idanshen/Self-Distillation) (`data/tooluse_data`, train and eval splits) |
| Skill metric | Exact / regex match of the tool call, as in the paper |
| Data size | Up to 1,000 training and 200 eval examples (all of them if fewer) |

## Methods compared

1. **Base**: no training.
2. **SFT**: LoRA SFT on the demonstrations, 1 epoch.
3. **SDFT**:
   - The **student** sees only the question.
   - The **teacher** is the same model, prompted with the question plus one demonstration, using the paper's template ("This is an example for a response to the question: … Now answer with a response of your own, including the thinking process.").
   - The student samples one answer per question (on-policy). The loss is the per-token KL between student and teacher over the full vocabulary, on the student's own tokens. The teacher gets no gradients.
   - **Teacher weights:** v1 uses the base model with LoRA switched off (an EMA with alpha 0). The paper's EMA teacher (alpha 0.01) is added if time allows.
   - **KL direction:** the paper writes reverse KL, but the official README says its results used forward KL. Use forward first, then try reverse, and report both.

## Forgetting

Measured with lm-evaluation-harness through the chat template, the same harness as notebook 03c of the learning repo:

- MMLU (5 per subject)
- HellaSwag (200 examples)
- IFEval (100 examples)

**Prior-ability score** = the average of the three.

## Results to report

| | Tool-use accuracy | MMLU | HellaSwag | IFEval | Prior-ability score | GPU time |
|---|---|---|---|---|---|---|
| Base | | | | | | – |
| SFT | | | | | | |
| SDFT | | | | | | |

Plus **one plot**: tool-use accuracy (y) against prior-ability score (x), with one point per method. Up and to the right is best.

## Fair-comparison rules

- **Same data, same LoRA config, same number of optimizer steps** for SFT and SDFT.
- **Hyperparameters:**
  - learning rate 1e-5 (also try 5e-5 if time allows)
  - effective batch 16
  - 1 epoch
  - cosine schedule, 10 warmup steps
  - gradient clipping 1.0
  - max generation 512 tokens (the paper used 2048; shorter to fit a T4)
- **Seeds:** two seeds for SFT and SDFT if compute allows. Report the spread.
- **Every number** comes from a saved JSON file.

## Compute budget (Kaggle T4, 30 GPU hours a week)

| Step | Estimate |
|---|---|
| SFT | ~15 min |
| SDFT (generation + student and teacher forward passes) | ~1.5–2 h |
| Evals | ~20 min per model |
| **Total, including a second seed** | **under 8 GPU hours** |

## Main risk, and the first check

SDFT only helps if the **teacher with a demonstration answers better than the student without one**. A 0.5B model may be too weak at in-context learning for that.

**Day-1 sanity check:** measure tool-use accuracy of the base model with and without the demonstration in its prompt.
- **If they're about equal,** the teacher adds no signal and SDFT can't work at this size. Report that, and try Qwen2.5-1.5B as a stretch.

## Timeline

| Date | Work |
|---|---|
| 12 Dec | Data loading, eval scripts, the teacher sanity check, base and SFT baselines |
| 13 Dec | `sdft.py`, plus a 200-step sanity run (loss falls, outputs stay readable) |
| 14 Dec | Full SDFT run and evaluation |
| 15 Dec | Second seed, the plot, write-up |

## Credit

Method and data: Shenfeld et al., *Self-Distillation Enables Continual Learning* (2026), [arXiv:2601.19897](https://arxiv.org/abs/2601.19897); code at [idanshen/Self-Distillation](https://github.com/idanshen/Self-Distillation). This repo is an independent small-scale reproduction.
