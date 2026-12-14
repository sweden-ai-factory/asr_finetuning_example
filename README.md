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
run_arrhenius.slurm      the job: environment check, download, training on 4 GPUs
tools/check_env.py       prints versions, cores and GPUs at the top of every log
tools/prefetch.py        downloads the model and FLEURS Swedish (only the first time)
tools/jupyter.slurm      starts JupyterLab on a GPU node (optional)
src/train.py             training, with validation loss and WER after every epoch
src/predict.py           transcribes the test set with any model and reports the WER
container/finetuning.def recipe of the container image with all the packages
requirements.txt         the package versions, if you use a venv instead of the container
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

Clone the repo on project storage (`/nobackup/proj/...`), not in `/home`.

**1. Build the container image.** All the packages (PyTorch, transformers, MLflow, ...)
are in one Apptainer image, built from `container/finetuning.def`. A ready-made copy
of the image on Arrhenius is planned; until then, build it as below. The GPU nodes
are ARM, so build it once on a GPU node; from the repo folder:

```bash
export APPTAINER_CACHEDIR=$PWD/.cache/apptainer
sbatch -A <your project>-gpu -p gpu --gpus=1 -c 16 --mem=128G -t 01:00:00 \
       -o build_%j.out --wrap "apptainer build --fakeroot finetuning.sif container/finetuning.def"
```

It takes a few minutes; `build_<jobid>.out` ends with `Build complete`.
`run_arrhenius.slurm` uses `finetuning.sif` in the repo folder; for an image
elsewhere, submit with `IMG=/path/to/image.sif sbatch run_arrhenius.slurm`.
Images are not allowed in `/home`.

**Or use a venv instead.** Create it on a GPU node: the GPU nodes are ARM and the
login node is x86, so a venv made on the login node does not run there.

```bash
srun -A <your project>-gpu -p gpu --gpus=1 -c 8 --mem=32G -t 00:20:00 --pty bash -l
module load GPU/Python/3.13.5-bare-gcc-2025b-eb
python3 -m venv .venv-arrhenius && source .venv-arrhenius/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
exit
```

Submit with
`VENV=.venv-arrhenius sbatch run_arrhenius.slurm`.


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

The log ends with the GPU-hours the job used.

**3. Test.** In a GPU session (`srun` as in step 1), from the repo folder:

```bash
export HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}
IMG=$PWD/finetuning.sif   # or the path to your image
apptainer exec --nv --bind /nobackup $IMG python src/predict.py          # original model
apptainer exec --nv --bind /nobackup $IMG python src/predict.py \
    --model_dir outputs/whisper-small.en_fleurs_sv_arrhenius \
    --out_file outputs/test_predictions.jsonl                            # fine-tuned model
```

With a venv, `module load` and `source` it, then run `python src/predict.py ...` directly.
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

## Tracking runs with MLflow (optional)

`train.py` can record each run with [MLflow](https://mlflow.org): the settings, the
training loss, learning rate and speed every 10 steps, the validation loss and WER
after every epoch, and at the end the training time, GPU-hours, peak GPU memory and
`history.json`. The runs are saved in `mlflow.db` in the repo folder; no server is
needed. WER is stored as a fraction (0.67 = 67 %). MLflow is in the container image;
with a venv, install it first (`pip install mlflow==3.18.1`, on a GPU node).

**Follow a run live.** Submit with `--mlflow`:

```bash
sbatch run_arrhenius.slurm --mlflow
```

The job then also starts the MLflow viewer on its node, and the log prints the
command to connect to it:

```bash
grep -A2 "MLflow viewer" logs/whisper_fleurs_sv_arrhenius_<jobid>.out
```

Run the printed `ssh` command in a terminal on your computer, then open the printed address in your browser. The viewer stops when the job ends.

**Compare runs after training.** Copy `mlflow.db` (and `mlruns/`, which holds
`history.json`) to your computer and open them there, with the same MLflow version:

```bash
pip install mlflow==3.18.1
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

and open `http://localhost:5000`. This costs no GPU hours. You can also start the
viewer in a GPU session on Arrhenius and connect the same way, but the GPU sits idle
while you look at the charts.

The viewer has no login: while it runs on Arrhenius, other users of the cluster could
open it if they know the node and port. Stop it when you are done.

## JupyterLab on a GPU node (optional)

To work in notebooks with the same packages and a GPU, start JupyterLab as a job, from the repo folder:

```bash
sbatch tools/jupyter.slurm
grep -A3 "JupyterLab:" logs/jupyter_<jobid>.out
```

Run the printed `ssh` command on your computer, then open the printed address; it contains the login token. The session runs for at most 1 hour (`#SBATCH -t`) and uses GPU hours the whole time, so stop it when you are done: `scancel <jobid>`.
The token is written to the job log, which other members of your project can read.

JupyterLab is in the container image; with a venv, install it first (`pip install jupyterlab==4.6.7`, on a GPU node) and submit with `VENV=.venv-arrhenius sbatch tools/jupyter.slurm`. 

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
| `could not open image` | `finetuning.sif` is not in the repo folder yet: build it first (step 1), or submit with `IMG=/path/to/image.sif` or `VENV=.venv-arrhenius` |
| `Exec format error`, or `No module named torch` (venv) | Create the venv on a GPU node, not the login node. In every session, run `module load` before `source .venv-arrhenius/bin/activate` |
| Job killed; `sacct -j <jobid> -o JobID,State,MaxRSS` shows `OUT_OF_MEMORY` | Raise `--mem`. Without it Arrhenius gives about 1.5 GB per core, and each extra worker needs about 1.5 GB more |
| Job hangs at the first batch, with no error | Keep `OMP_NUM_THREADS=1` (set in the Slurm script and at the top of the Python scripts). Forked DataLoader workers can hang otherwise, especially if you add your own CPU processing such as augmentation |
| `waiting for data` stays high in the log | Give the workers more cores: raise `--num_workers`, together with `--cpus-per-task` and `--mem` |
| No log file appears | Create `logs/` (`mkdir -p logs`) and submit from the repo folder |
| The log stays empty for a long time | Output is buffered; the script sets `PYTHONUNBUFFERED=1`. When running by hand, use `python -u` |
| `CUDA out of memory` with a bigger model | Lower `--per_device_batch_size`, or add `--gradient_checkpointing` |
| `bind [127.0.0.1]:<port>: Permission denied` when running the `ssh` command | That port is already in use on your computer (VS Code, for example, forwards ports by itself when an address appears in its terminal). Change the first number in `-L localhost:<port>:...` to another one and open `http://localhost:<that number>` |
| `channel ...: open failed: connect failed: Connection refused` in the `ssh` window | The viewer is not running anymore: the job has ended. See "Compare runs after training" |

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

Arrhenius GPU node (4 x GH200).

- Container image (2026-12-11): Python 3.13, torch 2.11.0+cu128, transformers 5.27.0,
  accelerate 1.16.0, datasets 5.2.0, soundfile 0.14.0, jiwer 4.0.0, numpy 2.5.4,
  mlflow 3.18.1, jupyterlab 4.6.7 (exact versions in `container/finetuning.def`).
- Venv (2026-12-07): Python 3.13.5 (`GPU/Python/3.13.5-bare-gcc-2025b-eb`),
  torch 2.11.0+cu128, transformers 5.25.0, accelerate 1.16.0, datasets 5.2.0,
  soundfile 0.14.0, jiwer 4.0.0, numpy 2.5.5; mlflow 3.18.1.

## Licences

- Model: openai/whisper-small.en, MIT.
- Dataset: FLEURS, CC BY 4.0. Conneau et al., "FLEURS: Few-shot Learning
  Evaluation of Universal Representations of Speech", IEEE SLT 2022.
- Code: MIT, see `LICENSE`.