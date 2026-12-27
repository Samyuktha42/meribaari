# MeriBaari — speaker-personalised Whisper ASR

A small research pipeline using TORGO head microphone utterances and LoRA adaptation of English Whisper-base.en. The supplied notebook previously produced 933 candidates (F01 121, F03 563, F04 249); these counts are not new experiment results.

## 1. Install into your existing cloned repository

Extract the ZIP **contents** into `D:\Sam\GHCI\meribaari` (not a nested meribaari folder). Keep the hidden existing `.git` directory. The existing TORGO data and manifest remain in `D:\Sam\GHCI`. The preserved notebook can be opened from inside the repository. A clean, trackable notebook is also supplied.

In a VS Code PowerShell terminal:

```powershell
cd D:\Sam\GHCI
.\.venv312\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r .\meribaari\requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Use the **.venv312** Python kernel (not the Microsoft Store global interpreter seen in the previous notebook output). Restart the kernel after package changes. The pinned Python 3.12 stack is a proposed compatible configuration; it has not been installed/tested on your laptop. First model download requires Hugging Face internet access. CUDA installation may take several GB.

## 2. Run the notebook

Open `MeriBaari_VSCode_Training.ipynb`. It preserves old output, including previous missing-script messages; those are historical. The new cells use the existing manifest, not a fresh data download. If needed rerun the original preprocessing section. Run new setup, split and CPU-only synthetic tests independently, then set RUN_SMOKE=True for the two-utterance GPU check. It evaluates on two validation examples, NOT test examples. Expect no meaningful WER from this run. Only after it succeeds, set RUN_EXPERIMENTS=True, starting with one speaker and size. The clean `MeriBaari_Run.ipynb` contains the new runner without historical paths/transcript outputs. It assumes the manifest is in the parent of the repository.

Direct CLI alternative from the repository with the venv activated:

```powershell
cd D:\Sam\GHCI\meribaari
python -m unittest discover -s tests -v
python training/prepare_splits.py --manifest ../manifest.csv --out runs/splits
python training/finetune_whisper_lora.py --manifest ../manifest.csv --speaker F01 --split runs/splits/F01.json --out runs/smoke/F01_2 --max_train 2 --epochs 1 --smoke --device cuda
python training/evaluate.py --manifest ../manifest.csv --speaker F01 --split runs/splits/F01.json --adapter runs/smoke/F01_2 --partition validation --out runs/smoke/F01_2_metrics.json --device cuda
```

Full experiment example (fresh output directory each time):

```powershell
python training/finetune_whisper_lora.py --manifest ../manifest.csv --speaker F01 --split runs/splits/F01.json --out runs/F01_10 --max_train 10 --device cuda
python training/evaluate.py --manifest ../manifest.csv --speaker F01 --split runs/splits/F01.json --adapter runs/F01_10 --out runs/F01_10_metrics.json --device cuda
```

## 3. Methodology

- Reads the existing CSV schema. Uses head microphone only. Resamples to mono 16 kHz, rejects empty/nonfinite/unreadable waveforms on access. Prompt transcripts are references, not human-verified ASR labels.
- Fixed seed 42; case/Unicode/punctuation-normalised exact prompt groups assigned wholly to train/validation/test, aiming at 80/10/10 by utterance count. Group boundaries can change counts, not overlap. Near-duplicate/paraphrases are not detected. Same-speaker study, not unseen-speaker generalisation; F01 has a single observed session.
- Stored split JSON is validated against a deterministic plan and manifest fingerprint. Fingerprint covers selected metadata/text, not audio bytes. Keep dataset unchanged. Nested prefixes of a shuffled training pool give 10/25/50/75/etc. recordings; each starts from fresh pretrained weights. Sizes exceeding actual pool are rejected by CLI; notebook skips them visibly.
- LoRA r=8, alpha=16, dropout=.05 on q/v attention projections, FP32 weights with CUDA FP16 autocast and gradient scaler, batch 1, gradient accumulation 8, AdamW LR 1e-4, clip norm 1, 5 epochs, non-reentrant gradient checkpointing. Validation loss chooses best epoch. No tuning on test metrics. The small sample sizes/validation groups yield noisy estimates.
- Checkpoints: adapter-only safetensors per epoch, best pointer, run-config, losses, completion record; no optimiser-resume support. Existing run directories are protected against overwrite. Change run tag or directory for a retry. 6GB may still be tight; close other GPU applications, use batch 1, and try CPU for debugging if necessary.
- Greedy baseline and adapted generation on identical held-out IDs, normalised corpus WER and CER (fractions, may exceed 1), training audio seconds, best epoch. Results may worsen. No clinical performance claim. Compare metrics within each speaker and protocol, not between different split seeds.
- Evaluation repeats baseline inference for each experiment; this trades speed for simple independent verification. Do not use test results to tune settings or select hyperparameters. A smoke result is not a test result.

## 4. Git

The archive includes no .git, audio, manifest, adapters or credentials. Keep TORGO and dataset-derived outputs private unless its terms explicitly allow redistribution. The preserved notebook contains old private output and is ignored by default. The clean notebook is intended for Git. Review all staged files and dataset usage conditions before publishing.

```powershell
cd D:\Sam\GHCI\meribaari
git status
git add training tests README.md requirements.txt .gitignore MeriBaari_Run.ipynb
git diff --cached --stat
git commit -m "Implement speaker-specific Whisper LoRA experiments"
# Only when you are ready to publish:
# git push -u origin main
```

No GitHub push has been performed. Running training writes to local runs/ only. Export only non-sensitive aggregate graphs/metrics after review.

## 5. Verification scope

Synthetic split tests and Python compilation are runnable without a model or dataset. The actual TORGO audio, CUDA GPU, Hugging Face weights and ML dependencies are not available in the build environment; the provided GPU smoke test is intended to verify those locally. No training or evaluation results are fabricated.
