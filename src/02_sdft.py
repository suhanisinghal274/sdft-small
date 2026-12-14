# %% [markdown]
# # 02 · SDFT: self-distillation fine-tuning on the tool-use skill
# For each training question:
# 1. the **student** (our model, LoRA on) sees only the question and **samples its own answer** (on-policy)
# 2. the **teacher** (the same model with LoRA off, so the original weights) sees the question **plus a demonstration**
#    and scores the student's answer token by token
# 3. we train the student so its next-token distribution moves toward the teacher's, on the student's own tokens
# Same data, LoRA config, learning rate and number of optimizer steps as the SFT baseline in notebook 01.

# %% Config
import os, sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
from common import (MODEL_ID, MAX_NEW, SEED, load_tooluse, teacher_prompt, tool_accuracy, prior_ability)
QUICK = os.environ.get("QUICK") == "1"           # QUICK=1: 32 questions and tiny evals, to test the pipeline
N_TRAIN = 32 if QUICK else int(os.environ.get("N_TRAIN", 1000))   # same 1,000 questions as the SFT baseline
KL = os.environ.get("KL", "forward")             # "forward" = KL(teacher||student), what the official README says was used;
                                                 # "reverse" = KL(student||teacher), what the paper's equation writes
LR = float(os.environ.get("LR", 5e-5))           # same as SFT in notebook 01
ACC = 16                                          # questions per optimizer step: effective batch 16, like SFT
GEN_BS = 8                                        # questions sampled at once (faster generation)
SKIP = 3                                          # official config skips the first 3 answer tokens in the loss
TEMP = 1.0                                        # sampling temperature for the student's own answers
TAG = os.environ.get("TAG", "")                   # suffix for result files, e.g. TAG=_reverse

# %% Imports and setup
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
torch.manual_seed(SEED)
os.makedirs("results", exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
train, held, eval_set = load_tooluse(tok, N_TRAIN, n_held=20 if QUICK else 100, n_eval=20 if QUICK else None)
print(f"train questions: {len(train)} | eval: {len(eval_set)} | KL: {KL} | LR: {LR}")

# %% Model: the same LoRA setup as SFT. LoRA off = the teacher's weights (an EMA teacher with alpha 0).
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda"), lora)
model.print_trainable_parameters()

# %% [markdown]
# ## The SDFT loss for one question

# %%
def chat_ids(user_text):
    """Token ids of the user message formatted with the chat template, ending where the assistant answer starts."""
    text = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")

def answer_logprobs(prompt_ids, ans_ids):
    """Log-probabilities (full vocabulary, float32) at the positions that predict each answer token."""
    ids = torch.cat([prompt_ids, ans_ids], dim=1)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(ids).logits[0]
    n = prompt_ids.shape[1]
    return F.log_softmax(logits[n - 1: ids.shape[1] - 1].float(), dim=-1)   # position i predicts token i+1

def sdft_loss(ex, ans_ids):
    """Per-token KL between student (question only) and teacher (question + demonstration), on the student's answer."""
    with torch.no_grad(), model.disable_adapter():               # teacher: original weights, no gradients
        t_logp = answer_logprobs(chat_ids(teacher_prompt(ex)), ans_ids)
    s_logp = answer_logprobs(chat_ids(ex["prompt"]), ans_ids)    # student: LoRA on, gradients flow
    t_logp, s_logp = t_logp[SKIP:], s_logp[SKIP:]                 # skip the first few answer tokens, like the official code
    if KL == "forward":   # sum_v p_teacher * (log p_teacher - log p_student)
        per_token = (t_logp.exp() * (t_logp - s_logp)).sum(-1)
    else:                 # sum_v p_student * (log p_student - log p_teacher)
        per_token = (s_logp.exp() * (s_logp - t_logp)).sum(-1)
    return per_token.mean()

# %% [markdown]
# ## Sampling the student's own answers (on-policy)

# %%
@torch.no_grad()
def sample_answers(rows):
    """Student answers to each question, sampled with temperature. Returns token-id tensors without padding."""
    tok.padding_side = "left"
    model.eval()
    chats = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True) for r in rows]
    enc = tok(chats, return_tensors="pt", padding=True).to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=1.0, top_k=0,
                             pad_token_id=tok.pad_token_id)
    model.train()
    answers = []
    for seq in out[:, enc.input_ids.shape[1]:]:
        keep = (seq != tok.pad_token_id).nonzero()             # drop right padding after the answer ended
        end = keep[-1].item() + 1 if len(keep) else 1
        if tok.eos_token_id in seq[:end].tolist():            # stop right after the first end-of-turn token
            end = seq[:end].tolist().index(tok.eos_token_id) + 1
        answers.append(seq[:end].unsqueeze(0))
    return answers

# %% [markdown]
# ## Training loop

# %%
steps = math.ceil(len(train) / ACC)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=min(10, steps // 5), num_training_steps=steps)
scaler = torch.amp.GradScaler("cuda")
model.train(); log, t0, step, in_window = [], time.time(), 0, 0
for i in range(0, len(train), GEN_BS):
    rows = train.select(range(i, min(i + GEN_BS, len(train))))
    answers = sample_answers(rows)
    for k, (ex, ans) in enumerate(zip(rows, answers)):
        if ans.shape[1] > SKIP + 1:                             # skip answers too short to give any loss tokens
            loss = sdft_loss(ex, ans)
            scaler.scale(loss / ACC).backward()
            log.append({"q": i + k, "loss": loss.item(), "answer_tokens": ans.shape[1]})
            in_window += 1
        # One optimizer step every ACC questions (checked even when this question was skipped).
        if ((i + k + 1) % ACC == 0 or i + k + 1 == len(train)) and in_window > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1; in_window = 0
            recent = log[-ACC:]
            print(f"step {step}/{steps}  loss {sum(r['loss'] for r in recent) / len(recent):.4f}  "
                  f"answer length {sum(r['answer_tokens'] for r in recent) / len(recent):.0f} tokens  "
                  f"{(time.time() - t0) / 60:.1f} min")
    if i % (ACC * 8) == 0:                                      # readability check: print one sampled answer now and then
        print("  sample answer:", tok.decode(answers[0][0], skip_special_tokens=True)[:300].replace("\n", " | "))

# %% [markdown]
# ## Evaluate: tool-use skill, then forgetting

# %%
sdft_acc, sdft_out = tool_accuracy(model, tok, eval_set)
print(f"SDFT tool-use accuracy (official eval): {sdft_acc:.3f}")
model.save_pretrained(f"outputs/sdft_adapter{TAG}")
del model; torch.cuda.empty_cache()
sdft_prior = prior_ability(f"pretrained={MODEL_ID},dtype=float16,peft=outputs/sdft_adapter{TAG}", quick=QUICK)

# %% Save
curve = [(j // ACC + 1, sum(r["loss"] for r in log[j:j + ACC]) / len(log[j:j + ACC])) for j in range(0, len(log), ACC)]
res = {"quick_run": QUICK, "n_train": len(train), "n_eval": len(eval_set), "kl": KL, "lr": LR,
       "sdft": {"tool_acc": sdft_acc, **sdft_prior},
       "loss_curve": curve, "minutes": round((time.time() - t0) / 60, 1),
       "examples": [{"instruction": eval_set[i]["instruction"], "gold": eval_set[i]["golden_answer"], "sdft": sdft_out[i][:600]}
                    for i in range(min(5, len(eval_set)))]}
json.dump(res, open(f"results/02_sdft{TAG}.json", "w"), indent=2)
r = res["sdft"]
print("| | tool-use acc | MMLU | HellaSwag | IFEval | prior avg |\n|---|---|---|---|---|---|")
print(f"| SDFT ({KL} KL) | {r['tool_acc']:.3f} | {r['mmlu']:.3f} | {r['hellaswag']:.3f} | {r['ifeval']:.3f} | {r['prior_avg']:.3f} |")
