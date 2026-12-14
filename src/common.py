"""Shared pieces for notebooks 02 and 03: data, the official scorer, generation and the forgetting evals.
Notebook 01 has the same code inline (it came first); these functions are identical copies of it."""
import os, re, json, subprocess
from collections import Counter
import torch
from datasets import load_from_disk

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN = 1536    # prompt + answer tokens for training (prompts carry API docs, so they are long)
MAX_NEW = 512     # tokens generated per answer
SEED = 0

# The paper's teacher prompt, word for word (official main.py).
TEACHER_TEMPLATE = ("\n{prompt}\n\nThis is an example for a response to the question:\n{demo}\n\n"
                    "Now answer with a response of your own, including the thinking process.\n")


# ---------- data ----------
def load_tooluse(tok, n_train, n_held=100, n_eval=None, seed=SEED):
    """Same split as notebook 01: shuffle the training rows, keep those that fit in MAX_LEN,
    hold out the last n_held for checks, train on the first n_train (None = all usable rows)."""
    if not os.path.exists("ext/sdft"):
        subprocess.run(["git", "clone", "-q", "--depth", "1",
                        "https://github.com/idanshen/Self-Distillation", "ext/sdft"], check=True)
    train_all = load_from_disk("ext/sdft/data/tooluse_data/train_data").shuffle(seed=seed)
    eval_set = load_from_disk("ext/sdft/data/tooluse_data/eval_data")
    if n_eval: eval_set = eval_set.select(range(n_eval))
    n_tok = lambda t: len(tok(t).input_ids)
    fits = train_all.filter(lambda ex: n_tok(ex["prompt"]) + n_tok(demo_text(ex)) + 32 <= MAX_LEN)
    held = fits.select(range(len(fits) - n_held, len(fits)))
    usable = len(fits) - n_held
    train = fits.select(range(usable if n_train is None else min(n_train, usable)))
    return train, held, eval_set


def demo_text(ex):
    """The demonstration, joined the same way as the official main.py."""
    return "\n".join(ex["golden_response"]).strip()


def teacher_prompt(ex):
    return TEACHER_TEMPLATE.format(prompt=ex["prompt"], demo=demo_text(ex))


# ---------- scoring (copied from the official eval_tooluse.py) ----------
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


# ---------- generation ----------
@torch.no_grad()
def generate(model, tok, user_texts, bs=8):
    """Greedy, batched, left-padded. Returns the generated text for each user message."""
    tok.padding_side = "left"
    was_training = model.training
    model.eval(); outs = []
    for i in range(0, len(user_texts), bs):
        chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
                 for t in user_texts[i:i + bs]]
        enc = tok(chats, return_tensors="pt", padding=True).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    if was_training: model.train()
    return outs


def tool_accuracy(model, tok, rows, with_demo=False):
    texts = [teacher_prompt(r) if with_demo else r["prompt"] for r in rows]
    responses = generate(model, tok, texts)
    scores = [is_correct(resp, r["golden_answer"]) for resp, r in zip(responses, rows)]
    return sum(scores) / len(scores), responses


# ---------- forgetting ----------
METRIC = {"mmlu": "acc,none", "hellaswag": "acc_norm,none", "ifeval": "prompt_level_strict_acc,none"}


def prior_ability(model_args, quick=False):
    """Same small benchmark set as notebook 01. Average of the three = prior-ability score."""
    import lm_eval
    limits = {"mmlu": 1 if quick else 5, "hellaswag": 20 if quick else 200, "ifeval": 10 if quick else 100}
    scores = {}
    for task, limit in limits.items():
        out = lm_eval.simple_evaluate(model="hf", model_args=model_args, tasks=[task], limit=limit, batch_size=8,
                                      apply_chat_template=True, fewshot_as_multiturn=True, random_seed=SEED,
                                      gen_kwargs="max_gen_toks=512")
        scores[task] = out["results"][task][METRIC[task]]
        print(task, round(scores[task], 3))
    scores["prior_avg"] = sum(scores[t] for t in limits) / len(limits)
    return scores
