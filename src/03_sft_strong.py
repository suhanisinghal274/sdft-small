# %% [markdown]
# # 03 · Stronger SFT: does more training cause forgetting?
# Notebook 01's SFT (1,000 examples, 1 epoch) learned the skill without measurable forgetting.
# The paper's headline is that SDFT forgets less than SFT, so we need an SFT setting that actually forgets
# before that comparison means anything. Here: all usable training examples (~3,800), 2 epochs, same LoRA and LR.

# %% Config
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
from common import MODEL_ID, MAX_LEN, SEED, load_tooluse, demo_text, tool_accuracy, prior_ability
QUICK = os.environ.get("QUICK") == "1"
N_TRAIN = 64 if QUICK else None        # None = every usable training row
EPOCHS = 1 if QUICK else int(os.environ.get("EPOCHS", 2))
LR = 5e-5

# %%
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
torch.manual_seed(SEED)
os.makedirs("results", exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
train, held, eval_set = load_tooluse(tok, N_TRAIN, n_held=20 if QUICK else 100, n_eval=20 if QUICK else None)
print(f"training examples: {len(train)} x {EPOCHS} epochs")

# %% Train (prompt-completion format: loss only on the demonstration)
data = Dataset.from_list([{"prompt": [{"role": "user", "content": r["prompt"]}],
                           "completion": [{"role": "assistant", "content": demo_text(r)}]} for r in train])
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
cfg = SFTConfig(output_dir="outputs/sft_strong", max_length=MAX_LEN, num_train_epochs=EPOCHS,
                per_device_train_batch_size=2, gradient_accumulation_steps=8, learning_rate=LR,
                lr_scheduler_type="cosine", warmup_steps=10, max_grad_norm=1.0, fp16=True,
                logging_steps=20, save_strategy="no", report_to="none", seed=SEED)
t0 = time.time()
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda")
trainer = SFTTrainer(model=base, args=cfg, train_dataset=data, processing_class=tok, peft_config=lora)
trainer.train()

# %% Evaluate: skill, then forgetting
acc, _ = tool_accuracy(trainer.model, tok, eval_set)
print(f"strong SFT tool-use accuracy: {acc:.3f}")
trainer.model.save_pretrained("outputs/sft_strong_adapter")
del trainer, base; torch.cuda.empty_cache()
prior = prior_ability(f"pretrained={MODEL_ID},dtype=float16,peft=outputs/sft_strong_adapter", quick=QUICK)

# %% Save
res = {"quick_run": QUICK, "n_train": len(train), "epochs": EPOCHS, "lr": LR,
       "sft_strong": {"tool_acc": acc, **prior}, "minutes": round((time.time() - t0) / 60, 1)}
json.dump(res, open("results/03_sft_strong.json", "w"), indent=2)
r = res["sft_strong"]
print("| | tool-use acc | MMLU | HellaSwag | IFEval | prior avg |\n|---|---|---|---|---|---|")
print(f"| SFT, {len(train)} x {EPOCHS} epochs | {r['tool_acc']:.3f} | {r['mmlu']:.3f} | {r['hellaswag']:.3f} | {r['ifeval']:.3f} | {r['prior_avg']:.3f} |")
