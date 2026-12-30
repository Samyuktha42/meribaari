# MeriBaari: speaker-personalised speech recognition

MeriBaari adapts OpenAI's `whisper-base.en` to one speaker with dysarthria using LoRA, and compares it with the unchanged model on recordings held out from training.

This is an offline research experiment. It is not an end-user app and not a clinical tool.

## Results

Eight TORGO speakers, 2,818 head-microphone recordings, 52 LoRA adapters. Averages at 75 training utterances, weighting speakers equally (lower is better):

| Model | WER | CER |
|---|---|---|
| General Whisper | 77.69% | 49.13% |
| Personalised | 48.15% | 29.27% |

Across all 52 runs, WER improved in 47 and worsened in 5. CER improved in 44, tied in 1 and worsened in 7. Per-run metrics are in `results/metrics/`, learning curves in `results/graphs/`.

### Limitations

- One random seed and small test sets (12 to 54 utterances).
- No confidence intervals or significance tests.
- Same-speaker evaluation only. It says nothing about unseen speakers or everyday conversation.
- Adaptation can make recognition worse for some speakers and training sizes, and personalised output still contains errors.

## Method

- **Data:** head microphone only. Bracketed instructions are removed from prompts. Recordings are skipped if the transcript is missing or has no letters, is marked `xxx`, refers to a picture file, or the audio is outside 0.2 to 30 seconds.
- **Splits:** about 80/10/10 per speaker, seed 42. Identical normalised prompts stay in the same partition. Training sizes are nested prefixes of one shuffled pool.
- **Model:** LoRA rank 8, alpha 16, dropout 0.05 on `q_proj` and `v_proj` (294,912 trainable parameters, about 0.4%).
- **Training:** AdamW, learning rate 1e-4, weight decay 0.01, batch size 1, gradient accumulation 8, gradient clipping 1.0, FP16 on GPU. No epoch cap; training stops after 8 epochs without a lower validation loss, and the best checkpoint is kept.
- **Evaluation:** greedy decoding, up to 128 new tokens. WER and CER on normalised text.

## Setup

Tested on Windows with Python 3.12 and an RTX 4050 laptop GPU (6 GB). Install CUDA PyTorch first, then the pinned packages:

```powershell
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

The first run downloads the Whisper model from Hugging Face.

## Data

Download `F.tar.bz2` and `M.tar.bz2` from the [TORGO database](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html) and extract them to `TORGO/F` and `TORGO/M`. The database is free for academic, non-profit use.

Citation: Rudzicz, F., Namasivayam, A.K., and Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from speakers with dysarthria. *Language Resources and Evaluation*, 46(4), 523–541.

## Run the full experiment

Open `MeriBaari_FM_EarlyStopping.ipynb`, set `PROJECT` in the first code cell to the folder that holds both `TORGO/` and this repository (cloned as `meribaari`), and run all cells in order. The inference example cells use variables from the same session as training.

## Run one experiment from the command line

From the repository folder, with TORGO in the parent folder:

```powershell
python -m unittest discover -s tests -v
python training/prepare_torgo.py --root ../TORGO --out ../manifest_FM.csv
python training/prepare_splits.py --manifest ../manifest_FM.csv --out runs/splits --speakers F01
python training/finetune_whisper_lora.py --manifest ../manifest_FM.csv --speaker F01 --split runs/splits/F01.json --out runs/F01_10 --max_train 10 --device cuda
python training/evaluate.py --manifest ../manifest_FM.csv --speaker F01 --split runs/splits/F01.json --adapter runs/F01_10 --out runs/F01_10_metrics.json --device cuda
```

Each run needs a new output folder.

## Privacy

Do not commit TORGO audio, transcripts, manifests or trained adapters. Before committing the notebook, clear any output that prints transcripts.
