# sdft-small

**Can a 0.5B model learn tool use without forgetting what it already knew?**
A small-scale reproduction of Self-Distillation Fine-Tuning (SDFT) on a free 16 GB T4 GPU.

**Write-up:** [LLM Post-Training From Scratch on a Free GPU: SFT, DPO, GRPO and Self-Distillation](https://medium.com/@singhal.suhani274/llm-post-training-from-scratch-on-a-free-gpu-sft-dpo-grpo-and-self-distillation-791550ffb17f) (Medium): the theory behind each method, worked examples, and what these results mean.

> Status: base, SFT (2 seeds), strong SFT and SDFT (forward KL) done (15 Dec 2026). **Short answer:** at 0.5B, SDFT neither learned the skill nor needed to protect anything; forgetting only appeared once SFT was pushed harder.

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
| Base | 0.196 | 0.470 | 0.455 | 0.180 | 0.368 | – |
| SFT (seed 0) | 0.299 | 0.474 | 0.475 | 0.180 | 0.376 | ~10 min |
| SFT (seed 1) | 0.289 | 0.474 | 0.475 | 0.120 | 0.356 | ~17 min* |
| *SFT, mean of 2 seeds* | *0.294* | *0.474* | *0.475* | *0.150* | *0.366* | |
| SFT strong (3,929 examples, 2 epochs) | **0.381** | 0.404 | 0.460 | 0.130 | 0.331 | ~51 min |
| SDFT (forward KL) | 0.175 | 0.477 | 0.460 | 0.170 | 0.369 | ~103 min |

![Tool-use accuracy vs prior-ability score](results/tradeoff.png)

Up and to the right is best. Made by `scripts/plot_results.py` from the files in `results/`. The two light-SFT seeds sit 0.02 apart on the x-axis purely from IFEval noise, so treat x-axis gaps of about 0.02 or less as noise.

## Day 1 findings (notebook 01, Kaggle T4)

- **The teacher has signal at 0.5B.** On 100 held-out training examples, the base model scores **0.10 without** a demonstration and **0.29 with** one. The gap (+0.19) is well outside the noise (about ±0.11), so SDFT's teacher is meaningfully better than its student.
- **SFT learned the skill.** Tool-use accuracy went 0.196 → 0.299 on the paper's 97 eval examples. That's +0.10, close to the noise band (about ±0.12) with this few examples. The base model often invents API responses or picks the wrong tool; the SFT model gives one clean `Action` / `Action Input`, and most remaining misses are argument details.
- **SFT did not measurably forget.** Prior-ability score 0.368 → 0.376 (MMLU 0.470 → 0.474, HellaSwag 0.455 → 0.475, IFEval 0.180 → 0.180). With LoRA r=16, 1 epoch and 1,000 examples, SFT barely touched general ability.
- **What that means for SDFT:** there's little forgetting left for SDFT to prevent in this setup. The SDFT comparison will mostly be about new-skill accuracy, unless a stronger SFT setting (more epochs, more data) produces measurable forgetting. That's worth testing too.
- **Scorer check:** the official scoring logic marks 95% of the official training demonstrations correct; the rest are multi-step answers it's strict about.
- **Changed from the spec:** learning rate 5e-5 instead of 1e-5, because a related GRPO run in the learning repo showed small learning rates barely move LoRA.

## Day 2 findings (notebook 02, Kaggle T4)

- **SDFT did not learn the skill at 0.5B.** Tool-use accuracy was 0.175, against 0.196 for the base model and 0.299 for SFT. The drop from base is inside the noise (about ±0.12), so the fair reading is "no change": same 1,000 questions, same LoRA, same learning rate (5e-5) and same number of optimizer steps as SFT.
- **SDFT did not forget either.** Prior-ability score was 0.369 against 0.368 for base (MMLU 0.477, HellaSwag 0.460, IFEval 0.170). But SFT didn't forget in this setup either, so SDFT's main selling point had nothing to show here.
- **Why, probably:** the teacher's advantage at 0.5B is real but small (0.29 with a demonstration vs 0.10 without). Most of the student's own samples are wrong, and a teacher that is right less than a third of the time gives a weak, noisy target. This fits the paper, where SDFT already learned less than SFT at 3B.
- **Cost:** SDFT took about 10x the GPU time of SFT (103 min vs ~10 min), almost all of it on-policy generation.
- **Known gap:** the Kaggle session restarted right after the run, and `results/02_sdft.json` (loss curve and sample answers) was lost. The numbers above are copied from the run's printed table into `results/02_sdft.json`, which says so in its `source` field. The loss curve wasn't checked, so a too-weak training signal can't be fully ruled out.
- **Next:** stronger SFT (all ~3,800 examples, 2 epochs) to test whether more SFT training causes forgetting. If it does, that's the setting where SDFT's forgetting advantage could show.

## Day 3 findings (notebook 03, stronger SFT)

- **More SFT, more skill.** Training on all 3,929 usable examples for 2 epochs raised tool-use accuracy to **0.381** (base 0.196, light SFT 0.299).
- **And now it forgets.** Prior-ability score fell 0.376 → **0.331**:
  - MMLU 0.474 → 0.404 (about −7 points; the noise on one score is about ±0.06 with 285 questions)
  - IFEval 0.180 → 0.130 (−5 points). The second SFT seed shows this is noise: light SFT alone scored 0.180 and 0.120 on two seeds
  - HellaSwag 0.475 → 0.460 (flat)
- **So the trade-off is real at 0.5B**, but only when SFT is pushed: the light run was free, the strong run bought +8 points of tool use with about −5 points of general ability.
- **What this means for SDFT:** this strong setting is where SDFT's forgetting advantage could actually show. But SDFT didn't learn the skill even in the light setting, and a matched strong SDFT run (3,929 × 2 on-policy) would cost about 7 GPU hours on a T4. I'm not running it; the cheaper, more useful test is SDFT on Qwen2.5-1.5B, where the teacher should be stronger.

## Day 4 check (notebook 04, second SFT seed)

Same light SFT as notebook 01 (same 1,000 examples, LoRA, learning rate and steps); only the training seed changed.

- **The SFT gain reproduces.** Tool-use accuracy 0.299 (seed 0) and 0.289 (seed 1): one question apart out of 97. Mean **0.294** vs base 0.196.
- **MMLU and HellaSwag didn't move** between seeds (0.474 and 0.475 both times): light LoRA SFT barely touches them.
- **IFEval did move: 0.180 → 0.120** with nothing changed but the seed. So IFEval on 100 prompts swings about 6 points from training randomness alone. Strong SFT's IFEval score (0.130) sits inside that range, so **MMLU (−7 points) is the forgetting signal to trust**, not IFEval.
- \*Time includes model download and evals on a fresh Kaggle session.

## Bottom line

| Question | Answer at 0.5B |
|---|---|
| Does SDFT learn the new skill? | No: 0.175 vs 0.196 base (inside the noise) |
| Does SDFT forget less than SFT? | Not testable in the light setting (neither forgot) |
| Does SFT forget at all? | Only when pushed: MMLU 0.474 → 0.404 at 3,929 × 2 epochs. IFEval moves just as much between two seeds of light SFT, so don't read it as forgetting |
| Is the SFT gain real? | Yes: 0.299 and 0.289 on two seeds (mean 0.294 vs base 0.196) |
| Cost | SDFT ~103 min vs SFT ~10 min for the same 1,000 questions |

For a practitioner with a small model and a T4, plain SFT with a modest budget gives the better skill-vs-forgetting trade-off here. SDFT's benefits, as the paper reports, need a model that's already good at learning from an in-context example.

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
