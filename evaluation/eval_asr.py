"""Zero-shot baselines and WER-vs-SNR for the VietASR (Whisper fine-tuning) project.

Reproduces the original split (train_test_split 80/10/10, random_state=42) on the FPT Open
Speech Dataset mirror (doof-ferb/fpt_fosd), then evaluates pretrained models on the test set:
  * clean audio, raw or with the project's preprocessing (noisereduce + RMS normalization);
  * additive white Gaussian noise at fixed SNRs.

WER is reported two ways:
  * "orig": the project's evaluate_model.py protocol (whitespace-only cleanup of predictions;
    references are already lowercased and punctuation-free from data_preprocess.py);
  * "norm": the project's normalize_text applied to predictions too, which is the fair way to
    compare a zero-shot model (which writes capitals and punctuation) with a fine-tuned one.

    python eval_asr.py split-check
    python eval_asr.py run --model openai/whisper-small --snr clean,20,10,5,0 --prep raw
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fosd" / "data"
OUT = ROOT / "results"
SR = 16000


# -- copied from the project's data_preprocess.py -------------------------------------------
def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r'[^\w\sàáảãạăắằẵẳặâầấậẫẩđèéẹẻẽêềếểễệìíịỉĩòóọỏõôồốổỗộơờớởỡợùúụủũưừứửữựỳýỵỷỹ]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def normalize_volume(audio, target_rms=0.1):
    rms = np.sqrt(np.mean(audio**2))
    return audio * (target_rms / rms) if rms > 0 else audio


def project_preprocess(audio):
    from noisereduce import reduce_noise

    if np.sum(np.abs(audio)) != 0:
        audio = reduce_noise(y=audio, sr=SR)
    return normalize_volume(audio).astype(np.float32)
# -------------------------------------------------------------------------------------------


def load_rows():
    import pyarrow.parquet as pq

    rows = []
    for f in sorted(glob.glob(str(DATA / "*.parquet"))):
        t = pq.read_table(f)
        paths = [a["path"] for a in t.column("audio").to_pylist()]
        rows += [(f, i, p, tr) for i, (p, tr) in enumerate(zip(paths, t.column("transcription").to_pylist()))]
    return rows


def test_split(rows, with_seen=False):
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.DataFrame({"idx": range(len(rows))})
    train, temp = train_test_split(df, test_size=0.2, random_state=42)
    _val, test = train_test_split(temp, test_size=0.5, random_state=42)
    out = [rows[i] for i in test["idx"]]
    if not with_seen:
        return out
    # The dataset repeats sentences across files, so a random utterance split puts the
    # same sentence in train and test; a fine-tuned decoder can memorize those.
    train_text = {normalize_text(rows[i][3]).strip() for i in train["idx"]}
    return out, [normalize_text(r[3]).strip() in train_text for r in out]


def load_audio(test_rows):
    import librosa
    import pyarrow.parquet as pq
    import soundfile as sf

    cache: dict[str, list] = {}
    out = []
    for f, i, _p, _tr in test_rows:
        if f not in cache:
            cache[f] = pq.read_table(f, columns=["audio"]).column("audio").to_pylist()
        x, sr = sf.read(io.BytesIO(cache[f][i]["bytes"]), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        out.append(librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x)
    return out


def add_noise(x, snr_db, seed):
    p = float(np.mean(x**2))
    if p == 0:
        return x
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(x)).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))
    return x + noise


def transcribe(model_id, audios, batch=32):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda").eval()
    preds = []
    for s in range(0, len(audios), batch):
        feats = proc.feature_extractor(audios[s : s + batch], sampling_rate=SR, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(feats.to("cuda", torch.float16), language="vi", task="transcribe",
                                 num_beams=1, do_sample=False, max_new_tokens=200)
        preds += proc.tokenizer.batch_decode(ids, skip_special_tokens=True)
    del model
    torch.cuda.empty_cache()
    return preds


def scores(refs, preds):
    import jiwer

    out = {}
    for name, hyp in (("orig", [" ".join(p.strip().split()) for p in preds]),
                      ("norm", [normalize_text(p) for p in preds])):
        r = [" ".join(x.strip().split()) for x in refs]
        # Per-utterance error and word counts for a bootstrap CI over utterances.
        errs, words = [], []
        for a, b in zip(r, hyp):
            m = jiwer.process_words(a, b if b else "<empty>")
            errs.append(m.substitutions + m.deletions + m.insertions)
            words.append(len(a.split()))
        errs, words = np.array(errs), np.array(words)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(1000):
            k = rng.integers(0, len(errs), len(errs))
            boots.append(errs[k].sum() / words[k].sum())
        out[name] = {
            "wer": float(errs.sum() / words.sum()),
            "wer_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "cer": float(jiwer.cer(r, [h if h else "<empty>" for h in hyp])),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split-check")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--snr", default="clean")
    r.add_argument("--prep", default="raw", choices=["raw", "project"])
    r.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    rows = load_rows()
    test, seen = test_split(rows, with_seen=True)
    if a.cmd == "split-check":
        print("total rows", len(rows), "test", len(test))
        for _f, _i, p, tr in test[:10]:
            print(p, "|", normalize_text(tr))
        return

    if a.limit:
        test, seen = test[: a.limit], seen[: a.limit]
    refs = [normalize_text(tr) for *_x, tr in test]
    t0 = time.time()
    clean = load_audio(test)
    print(f"loaded {len(clean)} clips in {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(exist_ok=True)
    tag = a.model.split("/")[-1]
    for snr in a.snr.split(","):
        t0 = time.time()
        audios = clean if snr == "clean" else [add_noise(x, float(snr), n) for n, x in enumerate(clean)]
        if a.prep == "project":
            audios = [project_preprocess(x) for x in audios]
        preds = transcribe(a.model, audios)
        sub = {k: scores([r for r, m in zip(refs, seen) if m == want], [p for p, m in zip(preds, seen) if m == want])["norm"]["wer"]
               for k, want in (("wer_norm_seen_in_train", True), ("wer_norm_unseen", False))}
        res = {"model": a.model, "snr": snr, "prep": a.prep, "n": len(test), **scores(refs, preds), **sub,
               "seconds": round(time.time() - t0, 1)}
        name = f"{tag}__{a.prep}__snr-{snr}"
        (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        with open(OUT / f"{name}.preds.jsonl", "w") as f:
            for (_f, _i, p, _tr), ref, pred, m in zip(test, refs, preds, seen):
                f.write(json.dumps({"file": p, "seen_in_train": m, "ref": ref, "pred": pred}, ensure_ascii=False) + "\n")
        print(f"{tag:22s} prep={a.prep:7s} snr={snr:5s} WER(orig)={res['orig']['wer']:.3f} "
              f"WER(norm)={res['norm']['wer']:.3f} [{res['norm']['wer_ci95'][0]:.3f},{res['norm']['wer_ci95'][1]:.3f}] "
              f"CER(norm)={res['norm']['cer']:.3f} ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
