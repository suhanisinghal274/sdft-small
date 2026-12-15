# %% [markdown]
# # 04 · Second seed for the light SFT baseline
# Notebook 01 trained SFT once (seed 0): tool-use accuracy 0.299 on 97 eval questions.
# One run can't tell us how much of that is luck. This notebook repeats the *same* SFT
# (same 1,000 examples, same LoRA, LR, batch and epochs) with a different training seed,
# so the README can report a mean and a spread instead of a single number.
# Only the training seed changes (LoRA init, data order, dropout); the data split stays fixed.

# %% Config
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
from common import MODEL_ID, MAX_LEN, load_tooluse, demo_text, tool_accuracy, prior_ability
QUICK = os.environ.get("QUICK") == "1"
TRAIN_SEED = int(os.environ.get("TRAIN_SEED", 1))   # notebook 01 used seed 0
N_TRAIN = 64 if QUICK else 1000
LR = 5e-5

# %%
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
torch.manual_seed(TRAIN_SEED)
os.makedirs("results", exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
train, held, eval_set = load_tooluse(tok, N_TRAIN, n_held=20 if QUICK else 100, n_eval=20 if QUICK else None)
print(f"training examples: {len(train)}, training seed {TRAIN_SEED}")

# %% Train: identical to notebook 01's SFT except the seed
data = Dataset.from_list([{"prompt": [{"role": "user", "content": r["prompt"]}],
                           "completion": [{"role": "assistant", "content": demo_text(r)}]} for r in train])
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
cfg = SFTConfig(output_dir=f"outputs/sft_seed{TRAIN_SEED}", max_length=MAX_LEN, num_train_epochs=1,
                per_device_train_batch_size=2, gradient_accumulation_steps=8, learning_rate=LR,
                lr_scheduler_type="cosine", warmup_steps=10, max_grad_norm=1.0, fp16=True,
                logging_steps=10, save_strategy="no", report_to="none", seed=TRAIN_SEED)
t0 = time.time()
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda")
trainer = SFTTrainer(model=base, args=cfg, train_dataset=data, processing_class=tok, peft_config=lora)
trainer.train()

# %% Evaluate: skill, then forgetting
acc, _ = tool_accuracy(trainer.model, tok, eval_set)
print(f"SFT (seed {TRAIN_SEED}) tool-use accuracy: {acc:.3f}")
adapter = f"outputs/sft_seed{TRAIN_SEED}_adapter"
trainer.model.save_pretrained(adapter)
del trainer, base; torch.cuda.empty_cache()
prior = prior_ability(f"pretrained={MODEL_ID},dtype=float16,peft={adapter}", quick=QUICK)

# %% Save, and compare with seed 0 from notebook 01
res = {"quick_run": QUICK, "n_train": len(train), "train_seed": TRAIN_SEED, "lr": LR,
       "sft": {"tool_acc": acc, **prior}, "minutes": round((time.time() - t0) / 60, 1)}
json.dump(res, open(f"results/04_sft_seed{TRAIN_SEED}.json", "w"), indent=2)
r = res["sft"]
print("| | tool-use acc | MMLU | HellaSwag | IFEval | prior avg |\n|---|---|---|---|---|---|")
print(f"| SFT seed {TRAIN_SEED} | {r['tool_acc']:.3f} | {r['mmlu']:.3f} | {r['hellaswag']:.3f} | {r['ifeval']:.3f} | {r['prior_avg']:.3f} |")
try:
    s0 = json.load(open("results/01_baselines.json"))["sft"]
    print(f"| SFT seed 0 (notebook 01) | {s0['tool_acc']:.3f} | {s0['mmlu']:.3f} | {s0['hellaswag']:.3f} | {s0['ifeval']:.3f} | {s0['prior_avg']:.3f} |")
    print(f"mean tool-use acc over 2 seeds: {(s0['tool_acc'] + r['tool_acc']) / 2:.3f}  (gap {abs(s0['tool_acc'] - r['tool_acc']):.3f})")
except FileNotFoundError:
    pass
