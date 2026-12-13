# %% [markdown]
# # 01 · Tool-use data, the teacher sanity check, and the base and SFT baselines
# Day 1 of the SDFT reproduction (see README.md). Everything here is what SDFT will be compared against:
# 1. load the paper's tool-use data and score answers exactly like the paper does
# 2. sanity check: does the model answer better WITH a demonstration in its prompt? (SDFT's teacher needs this)
# 3. baseline A: the base model, no training
# 4. baseline B: plain LoRA SFT on the demonstrations
# 5. forgetting: MMLU, HellaSwag and IFEval for base and SFT

# %% Config
import os
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
QUICK = os.environ.get("QUICK") == "1"        # QUICK=1: tiny version of everything, to test the pipeline in ~10 min
N_TRAIN = 64 if QUICK else int(os.environ.get("N_TRAIN", 1000))   # demonstrations used for SFT (and later SDFT)
N_HELD = 20 if QUICK else 100                 # held-out training rows for the teacher check (they have demonstrations)
N_EVAL = 20 if QUICK else None                # official eval set: None = all 97 examples
MAX_LEN = 1536    # tokens for prompt + answer in training; prompts include API docs, so they are long
MAX_NEW = 512     # tokens generated per answer; 95% of gold answers are far shorter
LR = 5e-5         # LoRA learning rate (the spec said 1e-5; notebook 05 in the learning repo showed 5e-6 was too small for LoRA)
SEED = 0

# %% Imports and setup
import json, re, subprocess, math
from collections import Counter
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
torch.manual_seed(SEED)
os.makedirs("results", exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)

# %% [markdown]
# ## 1. Data: the tool-use set shipped with the official SDFT code
# Each row: a prompt (the user's request plus the API documentation of the available tools),
# a golden_answer (the correct tool calls) and, in the training split, a golden_response (a full demonstration).

# %%
if not os.path.exists("ext/sdft"):                 # download the official repo once, only for its data folder
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/idanshen/Self-Distillation", "ext/sdft"], check=True)
train_all = load_from_disk("ext/sdft/data/tooluse_data/train_data").shuffle(seed=SEED)
eval_set = load_from_disk("ext/sdft/data/tooluse_data/eval_data")
if N_EVAL: eval_set = eval_set.select(range(N_EVAL))

def demo_text(ex):
    # The demonstration, joined the same way as the official main.py.
    return "\n".join(ex["golden_response"]).strip()

def n_tokens(text):
    return len(tok(text).input_ids)

# Keep training rows whose prompt + demonstration fit in MAX_LEN, so nothing is cut off.
fits = train_all.filter(lambda ex: n_tokens(ex["prompt"]) + n_tokens(demo_text(ex)) + 32 <= MAX_LEN)
held = fits.select(range(len(fits) - N_HELD, len(fits)))   # last rows: never trained on, used for the teacher check
train = fits.select(range(N_TRAIN))
print(f"train rows usable: {len(fits)} | SFT train: {len(train)} | held-out: {len(held)} | official eval: {len(eval_set)}")

# %% [markdown]
# ## 2. Scoring, copied from the official eval_tooluse.py
# Correct only if the set of tool names AND the merged JSON arguments both match the gold answer exactly.

# %%
def extract_actions(text):
    return re.findall(r"Action:\s*(\w+)", text)

def extract_action_inputs(text):
    merged = {}
    for block in re.findall(r"Action Input:\s*({.*?})", text, re.DOTALL):
        try:
            merged.update(json.loads(block))
        except json.JSONDecodeError:
            continue
    return merged

def is_correct(response, golden_answer):
    gt_actions = [item["Action"] for item in golden_answer]
    gt_inputs = {}
    for item in golden_answer:
        try:
            gt_inputs.update(json.loads(item["Action_Input"]))
        except Exception:
            pass
    return int(Counter(extract_actions(response)) == Counter(gt_actions) and extract_action_inputs(response) == gt_inputs)

# Self-test: demonstrations should score as correct. About 95% do; the rest are multi-step answers
# the official scorer is strict about (checked on all 4,046 training rows).
self_test = sum(is_correct(demo_text(r), r["golden_answer"]) for r in train) / len(train)
print(f"scorer self-test: {self_test:.1%} of training demonstrations score as correct")
assert self_test > 0.85, "scorer or data format changed"

# %% [markdown]
# ## 3. Generation helper (greedy, batched, left padding)

# %%
TEACHER_TEMPLATE = ("\n{prompt}\n\nThis is an example for a response to the question:\n{demo}\n\n"
                    "Now answer with a response of your own, including the thinking process.\n")   # the paper's exact wording

@torch.no_grad()
def generate(model, user_texts, bs=8):
    tok.padding_side = "left"
    model.eval(); outs = []
    for i in range(0, len(user_texts), bs):
        chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
                 for t in user_texts[i:i + bs]]
        enc = tok(chats, return_tensors="pt", padding=True).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return outs

def tool_accuracy(model, rows, with_demo=False):
    texts = [TEACHER_TEMPLATE.format(prompt=r["prompt"], demo=demo_text(r)) if with_demo else r["prompt"] for r in rows]
    responses = generate(model, texts)
    scores = [is_correct(resp, r["golden_answer"]) for resp, r in zip(responses, rows)]
    return sum(scores) / len(scores), responses

# %% [markdown]
# ## 4. Base model: tool-use accuracy, and the teacher sanity check

# %%
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda")
base_eval_acc, base_eval_out = tool_accuracy(base, eval_set)
student_acc, _ = tool_accuracy(base, held, with_demo=False)   # what SDFT's student sees
teacher_acc, teacher_out = tool_accuracy(base, held, with_demo=True)   # what SDFT's teacher sees
print(f"base model, official eval: {base_eval_acc:.3f}")
print(f"teacher check on {len(held)} held-out rows: without demo {student_acc:.3f} | with demo {teacher_acc:.3f}")
print("If 'with demo' is not clearly higher, the teacher adds no signal and SDFT can't help at this size.")

# %% [markdown]
# ## 5. Baseline B: LoRA SFT on the demonstrations
# Prompt-completion format: the loss is only on the demonstration, not on the long prompt.

# %%
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
sft_data = Dataset.from_list([{"prompt": [{"role": "user", "content": r["prompt"]}],
                               "completion": [{"role": "assistant", "content": demo_text(r)}]} for r in train])
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
cfg = SFTConfig(
    output_dir="outputs/sft", max_length=MAX_LEN, num_train_epochs=1,
    per_device_train_batch_size=2, gradient_accumulation_steps=8,   # effective batch 16, as in the spec
    learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=10, max_grad_norm=1.0,
    fp16=True, logging_steps=10, save_strategy="no", report_to="none", seed=SEED,
)
trainer = SFTTrainer(model=base, args=cfg, train_dataset=sft_data, processing_class=tok, peft_config=lora)
trainer.train()
sft_eval_acc, sft_eval_out = tool_accuracy(trainer.model, eval_set)
print(f"SFT, official eval: {sft_eval_acc:.3f} (base was {base_eval_acc:.3f})")
trainer.model.save_pretrained("outputs/sft_adapter")   # lm-eval loads it from here below

# %% [markdown]
# ## 6. Forgetting: the same small benchmark set for base and SFT

# %%
import lm_eval
del trainer, base; torch.cuda.empty_cache()
LIMITS = {"mmlu": 1 if QUICK else 5, "hellaswag": 20 if QUICK else 200, "ifeval": 10 if QUICK else 100}
METRIC = {"mmlu": "acc,none", "hellaswag": "acc_norm,none", "ifeval": "prompt_level_strict_acc,none"}

def prior_ability(model_args):
    scores = {}
    for task, limit in LIMITS.items():
        out = lm_eval.simple_evaluate(model="hf", model_args=model_args, tasks=[task], limit=limit, batch_size=8,
                                      apply_chat_template=True, fewshot_as_multiturn=True, random_seed=SEED,
                                      gen_kwargs="max_gen_toks=512")
        scores[task] = out["results"][task][METRIC[task]]
        print(task, round(scores[task], 3))
    scores["prior_avg"] = sum(scores[t] for t in LIMITS) / len(LIMITS)
    return scores

base_prior = prior_ability(f"pretrained={MODEL_ID},dtype=float16")
sft_prior = prior_ability(f"pretrained={MODEL_ID},dtype=float16,peft=outputs/sft_adapter")

# %% [markdown]
# ## 7. Save and print the table

# %%
res = {
    "quick_run": QUICK, "n_train": len(train), "n_eval": len(eval_set), "n_held": len(held), "lr": LR,
    "teacher_check": {"without_demo": student_acc, "with_demo": teacher_acc},
    "base": {"tool_acc": base_eval_acc, **base_prior},
    "sft": {"tool_acc": sft_eval_acc, **sft_prior},
    "examples": [{"instruction": eval_set[i]["instruction"], "gold": eval_set[i]["golden_answer"],
                  "base": base_eval_out[i][:600], "sft": sft_eval_out[i][:600]} for i in range(min(5, len(eval_set)))],
}
json.dump(res, open("results/01_baselines.json", "w"), indent=2)
print("| | tool-use acc | MMLU | HellaSwag | IFEval | prior avg |\n|---|---|---|---|---|---|")
for name in ["base", "sft"]:
    r = res[name]
    print(f"| {name} | {r['tool_acc']:.3f} | {r['mmlu']:.3f} | {r['hellaswag']:.3f} | {r['ifeval']:.3f} | {r['prior_avg']:.3f} |")
print(f"teacher check: without demo {student_acc:.3f}, with demo {teacher_acc:.3f}")
