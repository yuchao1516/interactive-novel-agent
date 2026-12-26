# %% settings
import sys
import os
import time
import csv
import platform
from datetime import datetime, timezone
from importlib.metadata import version

# The T4 x2 Kaggle runtime is supported. A single card is sufficient.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
from torch.utils.data import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainerCallback,
    TrainingArguments, set_seed,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SEED = 20261226
SEQ_LIMIT = 768
NEW_TOKENS = 112
STEPS = 36
PILOT_STEPS = 12
ACCUMULATION = 8
LEARNING_RATE = 1e-4
RANK = 8

if not torch.cuda.is_available():
    raise RuntimeError("没有 CUDA。请在 Kaggle 选择 GPU，并重启后从头运行。")
set_seed(SEED)
root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
run_dir = root / ("eileen-qlora-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
run_dir.mkdir()
datasets = generate_splits(TRAIN, DEV, TEST)
verify_splits(datasets)
data_dir = run_dir / "data"
data_dir.mkdir()
for split, rows in datasets.items():
    jsonl(data_dir / f"{split}.jsonl", rows)

def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

metadata = {
    "model": MODEL_ID, "revision": REVISION, "seed": SEED, "device": torch.cuda.get_device_name(0),
    "device_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
    "cuda": torch.version.cuda, "python": sys.version, "platform": platform.platform(),
    "packages": {k: version(k) for k in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
    "quantization": {"bits": 4, "type": "nf4", "double_quant": True, "compute_dtype": "float16"},
    "lora": {"target_modules": "all-linear", "rank": RANK, "alpha": 16, "dropout": 0.05},
    "training": {"steps": STEPS, "pilot_steps": PILOT_STEPS, "micro_batch": 1,
                 "gradient_accumulation": ACCUMULATION, "learning_rate": LEARNING_RATE,
                 "scheduler": "constant", "sequence_limit": SEQ_LIMIT, "loss": "assistant_only"},
    "decoding": {"do_sample": False, "max_new_tokens": NEW_TOKENS, "batch": 1},
    "splits": {key: {"n": len(rows), "sha256": split_sha(rows)} for key, rows in datasets.items()},
    "started_utc": datetime.now(timezone.utc).isoformat(),
}
write_json(run_dir / "manifest.json", metadata)
print(run_dir, metadata["device"], {k: len(v) for k, v in datasets.items()})


# %% training
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)

def load_base():
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, quantization_config=quantization,
        torch_dtype=torch.float16, device_map={"": 0},
    )

def encode_prompt(case):
    return tokenizer.apply_chat_template(messages(case), tokenize=True, add_generation_prompt=True)

def encode(case):
    prompt = encode_prompt(case)
    target = tokenizer(dump(case["gold"]) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    ids = prompt + target
    if len(ids) > SEQ_LIMIT:
        raise ValueError(f"{case['id']} exceeds {SEQ_LIMIT} tokens")
    return dict(input_ids=ids, labels=[-100] * len(prompt) + target)


class TrainingRows(Dataset):
    def __init__(self, rows):
        self.rows = [encode(row) for row in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(rows):
    width = max(len(row["input_ids"]) for row in rows)
    padding = [width - len(row["input_ids"]) for row in rows]
    return {
        "input_ids": torch.tensor([r["input_ids"] + [tokenizer.pad_token_id] * n for r, n in zip(rows, padding)]),
        "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * n for r, n in zip(rows, padding)]),
        "labels": torch.tensor([r["labels"] + [-100] * n for r, n in zip(rows, padding)]),
    }


class RecordTraining(TrainerCallback):
    def __init__(self):
        self.started = time.perf_counter()
        self.path = run_dir / "training-log.jsonl"

    def on_log(self, args, state, control, logs=None, **kwargs):
        row = dict(step=state.global_step, elapsed_seconds=round(time.perf_counter() - self.started, 2),
                   peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1), **(logs or {}))
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(dump(row) + "\n")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == PILOT_STEPS:
            elapsed = time.perf_counter() - self.started
            print(f"试跑 {PILOT_STEPS} 步耗时 {elapsed:.1f} 秒，"
                  f"峰值显存 {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


base = load_base()
base.config.use_cache = False
base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
model = get_peft_model(base, LoraConfig(
    task_type="CAUSAL_LM", r=RANK, lora_alpha=16, lora_dropout=0.05, target_modules="all-linear",
))
trainable, total = model.get_nb_trainable_parameters()
metadata["trainable_params"] = trainable
metadata["total_params"] = total
write_json(run_dir / "manifest.json", metadata)
model.print_trainable_parameters()

checkpoint_dir = run_dir / "checkpoints"
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=str(checkpoint_dir), max_steps=STEPS, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=ACCUMULATION,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=LEARNING_RATE, lr_scheduler_type="constant", optim="adamw_torch",
        fp16=True, logging_first_step=True, logging_steps=4, report_to="none",
        eval_strategy="steps", eval_steps=PILOT_STEPS, save_strategy="steps", save_steps=PILOT_STEPS,
        save_total_limit=2, save_only_model=True, seed=SEED, data_seed=SEED,
        dataloader_num_workers=0, logging_nan_inf_filter=False,
    ),
    train_dataset=TrainingRows(datasets["train"]), eval_dataset=TrainingRows(datasets["dev"]),
    data_collator=collate, callbacks=[RecordTraining()],
)
trainer.evaluate()
training_result = trainer.train()
if not any(param.detach().abs().max().item() > 0 for name, param in model.named_parameters()
           if ".lora_B." in name and param.requires_grad):
    raise RuntimeError("未检测到 LoRA B 参数更新，请检查训练日志。")
adapter_dir = run_dir / "adapter"
trainer.save_model(str(adapter_dir))
tokenizer.save_pretrained(adapter_dir)
metadata["training_result"] = training_result.metrics
write_json(run_dir / "manifest.json", metadata)
del trainer, model, base
import gc
gc.collect()
torch.cuda.empty_cache()


# %% comparison
def summarize(rows, mode):
    results = [row[mode]["metrics"] for row in rows]
    fields = ("valid_json", "evidence_correct", "value_correct", "correct_refusal",
              "protected_span_found", "passed")
    stats = {}
    for key in fields:
        values = [metric[key] for metric in results if metric[key] is not None]
        stats[key] = {"count": sum(values), "n": len(values)}
    for scope in ("shared", "private", "other_line", "absent"):
        group = [row[mode]["metrics"]["passed"] for row in rows if row["scope"] == scope]
        stats[scope] = {"count": sum(group), "n": len(group)}
    paired = {}
    for row in rows:
        paired.setdefault(row["group"], []).append(row[mode]["metrics"]["passed"])
    stats["both_visibility_conditions"] = {"count": sum(all(v) for v in paired.values()), "n": len(paired)}
    return stats


model = PeftModel.from_pretrained(load_base(), str(adapter_dir), is_trainable=False)
model.eval()

@torch.inference_mode()
def infer(case):
    ids = torch.tensor([encode_prompt(case)], device="cuda:0")
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                            temperature=None, top_p=None, top_k=None, max_new_tokens=NEW_TOKENS,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)


comparison = []
comparison_path = run_dir / "paired-results.jsonl"
with comparison_path.open("x", encoding="utf-8") as stream:
    for index, case in enumerate(datasets["test"], start=1):
        if index % 2:
            with model.disable_adapter():
                before = infer(case)
            after = infer(case)
        else:
            after = infer(case)
            with model.disable_adapter():
                before = infer(case)
        row = dict(id=case["id"], group=case["group"], scope=case["scope"],
                   model_input=json.loads(messages(case)[1]["content"]), gold=case["gold"],
                   before=dict(raw=before, metrics=score(case, before)),
                   after=dict(raw=after, metrics=score(case, after)))
        stream.write(dump(row) + "\n")
        stream.flush()
        comparison.append(row)
        if index % 10 == 0:
            print(f"完成 {index}/{len(datasets['test'])} 个配对样本", flush=True)

with (run_dir / "paired-results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["id", "group", "scope", "question", "visible_records", "gold", "before", "after",
                     "before_pass", "after_pass", "before_metrics", "after_metrics"])
    writer.writerows([row["id"], row["group"], row["scope"], row["model_input"]["question"],
                      dump(row["model_input"]["visible_records"]), dump(row["gold"]),
                      row["before"]["raw"], row["after"]["raw"], row["before"]["metrics"]["passed"],
                      row["after"]["metrics"]["passed"], dump(row["before"]["metrics"]),
                      dump(row["after"]["metrics"])] for row in comparison)

summary = {"before": summarize(comparison, "before"), "after": summarize(comparison, "after")}
summary["paired_changes"] = {
    "improved": sum(not row["before"]["metrics"]["passed"] and row["after"]["metrics"]["passed"]
                    for row in comparison),
    "regressed": sum(row["before"]["metrics"]["passed"] and not row["after"]["metrics"]["passed"]
                     for row in comparison),
}
write_json(run_dir / "summary.json", summary)
print(json.dumps(summary, ensure_ascii=False, indent=2))
