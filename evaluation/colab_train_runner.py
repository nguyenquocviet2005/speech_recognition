"""Colab runner: re-create the lost VietASR fine-tune with the original recipe, then evaluate it.

Faithful to the project's finetune_whisper_*.py: whisper-small, labels from the plain
processor (no <|vi|><|transcribe|> prefix), lr 1e-4, warmup 500, effective batch 8, 3 epochs,
fp16, training audio passed through noisereduce + RMS normalization, same 80/10/10 split
(random_state=42). Batch 2 x 4 accumulation is run as 8 x 1: same steps (7,776), same math.
"""

import os
import subprocess
import sys
import time

BASE = "/content/VietASR_eval"
OUT = "/content/out"
os.makedirs(OUT, exist_ok=True)
t_start = time.time()


def log(msg):
    print(f"[{time.time() - t_start:7.0f}s] {msg}", flush=True)


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "noisereduce", "jiwer"], check=True)
from huggingface_hub import snapshot_download  # noqa: E402

snapshot_download("doof-ferb/fpt_fosd", repo_type="dataset", local_dir=f"{BASE}/data/fosd")
log("dataset downloaded")

sys.path.insert(0, BASE)
import io  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import (  # noqa: E402
    Trainer,
    TrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from eval_asr import load_rows, normalize_text, project_preprocess  # noqa: E402

rows = load_rows()
df = pd.DataFrame({"idx": range(len(rows))})
train_df, temp = train_test_split(df, test_size=0.2, random_state=42)
train_rows = [rows[i] for i in train_df["idx"]]
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    train_rows = train_rows[:64]
log(f"rows {len(rows)} train {len(train_rows)}")

_tables = {}


def decode_and_prep(row):
    import librosa
    import soundfile as sf

    f, i, _p, tr = row
    if f not in _tables:
        _tables[f] = pq.read_table(f, columns=["audio"]).column("audio")
    x, sr = sf.read(io.BytesIO(_tables[f][i].as_py()["bytes"]), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    x = project_preprocess(x)
    # int16 keeps 20k clips in RAM; RMS-normalized audio can exceed 1.0, so scale by peak.
    peak = float(np.max(np.abs(x))) or 1.0
    return (np.clip(x / peak, -1, 1) * 32767).astype(np.int16), peak, normalize_text(tr)


with Pool(os.cpu_count()) as pool:
    prepped = pool.map(decode_and_prep, train_rows, chunksize=64)
log(f"preprocessed {len(prepped)} clips with {os.cpu_count()} processes")

processor = WhisperProcessor.from_pretrained("openai/whisper-small")  # as in the original: no language set
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model.generation_config.language = "vi"
model.generation_config.task = "transcribe"


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return len(prepped)

    def __getitem__(self, k):
        a, peak, text = prepped[k]
        audio = a.astype(np.float32) / 32767 * peak
        feats = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        return {"input_features": feats, "labels": processor.tokenizer(text).input_ids}


@dataclass
class Collator:  # copied from the project
    processor: object

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


args = TrainingArguments(
    output_dir=f"{OUT}/ckpt",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=1,
    num_train_epochs=3,
    learning_rate=1e-4,
    warmup_steps=500,
    fp16=True,
    save_steps=1000,
    save_total_limit=2,
    save_only_model=True,
    logging_steps=100,
    eval_strategy="no",
    dataloader_num_workers=4,
    report_to=[],
    remove_unused_columns=False,
    max_steps=10 if SMOKE else -1,
)
trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=Collator(processor),
                  processing_class=processor)
trainer.train()
log("training done")

# Keep the step-7000 checkpoint (the one the original project evaluated) and the final one.
for step in ("7000", str(trainer.state.global_step)):
    src = f"{OUT}/ckpt/checkpoint-{step}"
    if not os.path.isdir(src):
        continue
    m = WhisperForConditionalGeneration.from_pretrained(src, torch_dtype=torch.float16)
    m.generation_config.language, m.generation_config.task = "vi", "transcribe"
    dst = f"{OUT}/whisper-small-vi-repro-{step}"
    m.save_pretrained(dst)
    processor.save_pretrained(dst)
    log(f"saved {dst}")

ev = [sys.executable, f"{BASE}/eval_asr.py", "run"]
if SMOKE:
    ev += ["--limit", "32"]
for step in ("7000", str(trainer.state.global_step)):
    mdir = f"{OUT}/whisper-small-vi-repro-{step}"
    if os.path.isdir(mdir):
        subprocess.run(ev + ["--model", mdir, "--snr", "clean,20,10,5,0", "--prep", "project"], check=False)
        subprocess.run(ev + ["--model", mdir, "--snr", "clean,10,0", "--prep", "raw"], check=False)
log("eval done")
subprocess.run(["tar", "czf", f"{OUT}/results.tgz", "-C", BASE, "results"], check=False)
subprocess.run(["cp", "-r", f"{OUT}/ckpt/trainer_state.json", OUT], check=False)
for d in sorted(os.listdir(f"{OUT}/ckpt")):
    st = f"{OUT}/ckpt/{d}/trainer_state.json"
    if os.path.exists(st):
        subprocess.run(["cp", st, f"{OUT}/trainer_state_{d}.json"], check=False)
log("ALL_DONE")
