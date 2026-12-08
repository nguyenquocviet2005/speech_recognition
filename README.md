# Vietnamese ASR: fine-tuning Whisper-small

Fine-tunes `openai/whisper-small` for Vietnamese speech recognition on the
[FPT Open Speech Dataset](https://data.mendeley.com/datasets/k9sxg2twv4/4) (FOSD, about 26k
utterances). The repo has the data pipeline, training script, evaluation (including robustness
to noise) and a Gradio demo.

**Result:** fine-tuning lowers word error rate from **41.7% to 18.7%** on test sentences
that never appear in the training set. On the full test set it reaches 16.8%. That figure is
flattered by sentence leakage, explained below.

## Results

All numbers come from the same 2,592-utterance test set. It is the project's 80/10/10 split
with `random_state=42`, rebuilt from the Hugging Face mirror
[`doof-ferb/fpt_fosd`](https://huggingface.co/datasets/doof-ferb/fpt_fosd).
WER uses the same text normalization for references and predictions: lowercase, punctuation
removed. The model was retrained in December 2026 with the recipe below on a Colab L4
(58 min), because the original checkpoint was lost. The original run logged 18.7% WER at
step 7000; the retrained step-7000 checkpoint gives 17.5%.

### Clean audio

| Model | WER | 95% CI | WER, test sentence also in train | WER, unseen sentence | CER |
|---|---|---|---|---|---|
| `openai/whisper-small` (zero-shot) | 40.6% | 38.4–43.2 | 35.6% | 41.7% | 22.5% |
| **This project** (fine-tuned, 3 epochs) | **16.8%** | 16.0–17.6 | 8.3% | **18.7%** | 9.0% |
| `vinai/PhoWhisper-small` (reference) | 4.6% | 4.0–5.2 | 1.7% | 5.2% | 3.0% |

CIs come from bootstrapping over utterances.

**Train/test sentence leakage.** FOSD reads 23% of its sentences more than once, in different
files. A random split by utterance therefore leaves 18.9% of test sentences (490 / 2,592) with
an identical sentence in the training set. On those sentences the fine-tuned model's WER drops
to 8.3%. That points to memorized text, not better recognition. The unseen-sentence column is
the honest measure. A sentence-disjoint split would remove the leakage.

**PhoWhisper** was fine-tuned from the same base model on 844 h of Vietnamese, about 40 times
more data. It is a reference point, not a like-for-like baseline. It shows the same seen/unseen
gap (1.7% vs 5.2%), which suggests FOSD was part of its training data.

### Robustness to noise

White Gaussian noise was added at fixed signal-to-noise ratios. "+ denoise" applies this
project's preprocessing (`noisereduce` followed by RMS volume normalization) before
recognition.

| SNR | Whisper-small | Whisper-small + denoise | This project | This project + denoise | PhoWhisper | PhoWhisper + denoise |
|---|---|---|---|---|---|---|
| clean | 40.6% | 43.6% | 16.8% | 16.7% | 4.6% | 9.0% |
| 20 dB | 44.0% | – | – | 19.8% | 7.3% | – |
| 10 dB | 52.7% | 64.4% | 33.6% | 29.5% | 13.4% | 21.6% |
| 5 dB | 63.4% | – | – | 39.0% | 20.4% | – |
| 0 dB | 81.6% | 95.7% | 63.3% | 54.1% | 32.8% | 44.7% |

Denoising **hurts** the two models that never saw it in training: zero-shot Whisper and
PhoWhisper both get worse at every SNR tested. It **helps** the model trained on denoised audio, by 4 to
9 points under noise. The gain comes from using the same preprocessing at training and
inference, not from denoising itself.

Per-run metrics are in [`evaluation/results/`](evaluation/results/).

## Known issues

These were found while re-evaluating and are not yet fixed in the training code:

1. **Sentence leakage between train and test** (see above).
2. **Preprocessing differs between training and the demo.** Training denoises (stationary) and
   then normalizes volume. [`app.py`](app.py) normalizes first and then denoises with
   `stationary=False`.
3. **Training labels lack the `<|vi|><|transcribe|>` prefix.** The processor is created
   without a language, while generation forces those tokens. The model still learns, but the
   decoder prompt differs between training and inference.

## Training setup

From [`finetune_whisper_vietnamese.py`](finetune_whisper_vietnamese.py):

| | |
|---|---|
| Base model | `openai/whisper-small` (244M parameters) |
| Data | FOSD, 80/10/10 random split (`random_state=42`); 20.7k training utterances |
| Preprocessing | resample to 16 kHz, `noisereduce`, RMS volume normalization, lowercase text without punctuation |
| Optimizer | AdamW, learning rate 1e-4, 500 warmup steps, linear decay |
| Batch | 2 per device × 4 gradient accumulation = 8 |
| Epochs | 3 (7,776 steps), fp16 |

## Repository structure

```
├── data_preprocess.py / .ipynb          # audio cleaning, text normalization, train/val/test split
├── finetune_whisper_vietnamese.py / .ipynb  # training script
├── finetune_whisper_clean.py            # same training script, refactored into functions
├── evaluate_model.py                    # original evaluation (loss, WER, CER)
├── app.py, run_app.sh                   # Gradio demo with microphone input
└── evaluation/
    ├── eval_asr.py                      # baselines, WER vs SNR, seen/unseen split
    ├── colab_train_runner.py            # retraining + evaluation in one Colab run
    └── results/                         # per-run metrics (JSON)
```

## Usage

```bash
pip install -r requirements.txt

# Data: put FOSD under data/ (mp3/ + transcriptAll.txt), then
python data_preprocess.py
python finetune_whisper_vietnamese.py
python evaluate_model.py

# Demo
python app.py
```

Re-running the evaluation tables (downloads FOSD from the Hugging Face mirror):

```bash
pip install noisereduce jiwer
hf download doof-ferb/fpt_fosd --repo-type dataset --local-dir evaluation/data/fosd
python evaluation/eval_asr.py run --model openai/whisper-small --snr clean,20,10,5,0 --prep raw
python evaluation/eval_asr.py run --model vinai/PhoWhisper-small --snr clean,10,0 --prep project
```

## Acknowledgments

- [Whisper](https://github.com/openai/whisper) (OpenAI) and Hugging Face Transformers.
- FPT Open Speech Dataset, FPT Corporation (CC BY 4.0).
- [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-small) (VinAI Research), used as a reference model.
