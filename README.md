# Whisper fine-tuning on Arrhenius: teaching an English-only model Swedish

This package fine-tunes **openai/whisper-small.en**, a speech recognition model
that only knows English, on Swedish speech from **FLEURS**, using one Arrhenius
GPU node (4 x GH200). One job takes about 6 minutes. On the test set, the word
error rate (WER) drops from 152.5 % to 66.9 %.

The point is the workflow, not the score: how to download speech data, turn
audio into model input, train on 4 GPUs and measure the result. A good Swedish
model needs far more data; for real use, see [KB-Whisper](https://huggingface.co/KBLab).

The recipe is the one from the Hugging Face blog
[Fine-Tune Whisper For Multilingual ASR](https://huggingface.co/blog/fine-tune-whisper),
adapted to Arrhenius (see [Differences from the blog](#differences-from-the-blog)).

## Files

```
run_arrhenius.slurm    the job: environment check, download, training on 4 GPUs
tools/check_env.py     prints versions, cores and GPUs at the top of every log
tools/prefetch.py      downloads the model and FLEURS Swedish 
src/train.py           training, with validation loss and WER after every epoch
src/predict.py         transcribes the test set with any model and reports the WER
requirements.txt       the package versions this was tested with
```

## How the data reaches the model

Each clip goes through these steps:

1. **Download** (`prefetch.py`, once): FLEURS `sv_se` is saved to `data/fleurs_sv`.
   The audio stays as the original file bytes; it is not decoded yet.
2. **Decode** (`load_audio` in `train.py`): `soundfile` turns the bytes into a list
   of numbers, 16,000 per second (the waveform).
3. **Spectrogram** (Whisper's feature extractor): the clip is padded to 30 s, cut
   into 25 ms slices every 10 ms, and for each slice the strength of 80 pitch bands
   is measured. Result: an 80 x 3000 "picture" of the sound.
4. **Labels**: the transcript is turned into token ids; padding is set to -100
   so the model is not trained on it.

Steps 2-4 run in **DataLoader workers**: separate CPU processes that prepare the
next batches while the GPU trains on the current one. The job uses 16 CPU cores:
on each GPU, 1 core drives the training and 3 run workers.

## Running it

**1. Create the environment, on a GPU node.** The GPU nodes are ARM and the login
node is x86, so a venv made on the login node does not run on the GPU nodes.
Clone the repo on project storage (`/nobackup/proj/...`), not in `/home`.

```bash
srun -A <your project>-gpu -p gpu --gpus=1 -c 8 --mem=32G -t 00:20:00 --pty bash -l
module load GPU/Python/3.13.5-bare-gcc-2025b-eb
python3 -m venv .venv-arrhenius && source .venv-arrhenius/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
exit
```


**2. Train.** Set your account in `#SBATCH -A`, then from the repo folder on the
login node:

```bash
mkdir -p logs
sbatch run_arrhenius.slurm
tail -f logs/whisper_fleurs_sv_arrhenius_<jobid>.out
```

The job downloads the model and data itself (Arrhenius compute nodes have
internet). Options after the script name are passed to `train.py`, e.g.
`sbatch run_arrhenius.slurm --epochs 10`. The model is saved to
`outputs/whisper-small.en_fleurs_sv_arrhenius` after every epoch.

**3. Test.** In a GPU session (`srun` as in step 1, then `module load` and `source`):

```bash
python src/predict.py                                                   # original model
python src/predict.py --model_dir outputs/whisper-small.en_fleurs_sv_arrhenius \
                      --out_file outputs/test_predictions.jsonl         # fine-tuned model
```

`--out_file` saves every reference/prediction pair, one JSON line per clip.

## Results

Arrhenius, 4 x GH200, 5 epochs, batch size 16 per GPU, learning rate 1e-5:

| | validation WER (330 clips) | test WER (759 clips) |
|---|---|---|
| original whisper-small.en | 158.4 % | 152.5 % |
| after fine-tuning | 66.6 % | 66.9 % |

Training takes 3.3 min, the whole job about 6 min. Peak GPU memory is 18 GB
(of 96 GB); peak CPU memory of the job is about 35 GB.

**How to read these numbers.** WER counts wrong, missing and extra words, divided
by the number of words in the correct transcript. Extra words have no limit, so
WER can exceed 100 %. That is what happens before training: the model does not
understand Swedish and invents English sentences, sometimes until it hits the
128-token limit. After training it writes Swedish. Most remaining errors are
misspellings ("stenner" for "stenar") and compound words split in two
("göver nörs taben"), which costs 2-3 word errors each. FLEURS has 2,385 training
clips (about 1,000 different sentences), so the WER levels off after a few epochs.

## Changing the setup

**Another Whisper model.** Change `MODEL=` in `run_arrhenius.slurm`, and pass the
same name to `predict.py` with `--model_dir`. Multilingual models (names without
`.en`, e.g. `openai/whisper-small`) already know Swedish; the language is set with
`--language` (default `swedish`). For bigger models, lower `--per_device_batch_size`
or add `--gradient_checkpointing`. `large-v3` uses 128 pitch bands instead of 80;
this is handled automatically.

**Your own data.** Save a dataset with `save_to_disk` that has `train`,
`validation` and `test` splits, an `audio` column with the file bytes (any format
`soundfile` reads: WAV, FLAC, OGG, MP3) and a transcript column. Pass
`--data_dir` and, if the column is not called `transcription`, `--text_column`.
Clips are converted to mono 16 kHz, and anything beyond 30 s is cut.
Keep the audio as bytes and let `soundfile` decode it, as `prefetch.py` does:
the default decoder of `datasets` (torchcodec) needs FFmpeg, which the
Arrhenius GPU nodes do not have.

**More or fewer workers.** `--num_workers` is per GPU. Each worker needs a core
and about 1.5 GB of RAM. Keep `--cpus-per-task` at least GPUs x (workers + 1) and
`--mem` at about 15 GB + 1.5 GB x workers x GPUs, plus a margin. 3 workers per GPU
keep up with the GPUs for this example.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Exec format error`, or `No module named torch` | Create the venv on a GPU node, not the login node. In every session, run `module load` before `source .venv-arrhenius/bin/activate` |
| Job killed; `sacct -j <jobid> -o JobID,State,MaxRSS` shows `OUT_OF_MEMORY` | Raise `--mem`. Without it Arrhenius gives about 1.5 GB per core, and each extra worker needs about 1.5 GB more |
| Job hangs at the first batch, with no error | Keep `OMP_NUM_THREADS=1` (set in the Slurm script and at the top of the Python scripts). Forked DataLoader workers can hang otherwise, especially if you add your own CPU processing such as augmentation |
| `waiting for data` stays high in the log | Give the workers more cores: raise `--num_workers`, together with `--cpus-per-task` and `--mem` |
| No log file appears | Create `logs/` (`mkdir -p logs`) and submit from the repo folder |
| The log stays empty for a long time | Output is buffered; the script sets `PYTHONUNBUFFERED=1`. When running by hand, use `python -u` |
| `CUDA out of memory` with a bigger model | Lower `--per_device_batch_size`, or add `--gradient_checkpointing` |

## Differences from the blog

| Blog | Here | Why |
|---|---|---|
| Common Voice 11 | FLEURS `sv_se` | Common Voice is no longer on the Hugging Face Hub |
| `datasets` decodes the audio | `soundfile` decodes it | torchcodec does not work on the Arrhenius GPU nodes |
| `Seq2SeqTrainer` | own loop with `accelerate` | every step is visible and easy to change |
| `evaluate.load("wer")` | `jiwer` | nothing downloaded at run time |
| `forced_decoder_ids` | `generation_config.language` / `task` (none for `.en` models) | `forced_decoder_ids` is deprecated |
| fp16 | bf16 compute, fp32 weights | bf16 needs no loss scaling on H100 |


## Tested with

Arrhenius GPU node (4 x GH200), 2026-12-07: Python 3.13.5
(`GPU/Python/3.13.5-bare-gcc-2025b-eb`), torch 2.11.0+cu128, transformers 5.25.0,
accelerate 1.16.0, datasets 5.2.0, soundfile 0.14.0, jiwer 4.0.0, numpy 2.5.5.

## Licences

- Model: openai/whisper-small.en, MIT.
- Dataset: FLEURS, CC BY 4.0. Conneau et al., "FLEURS: Few-shot Learning
  Evaluation of Universal Representations of Speech", IEEE SLT 2022.