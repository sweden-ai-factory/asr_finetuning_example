# tools/prefetch.py
"""
Download everything the training job needs, so the job itself can run offline.
Run this ONCE on a node with internet access (on Arrhenius the compute nodes have
internet, so the Slurm script runs it; on clusters without, run it on the login node).

  - model    -> HF cache ($HF_HOME, must be the same path as in the slurm script!)
  - dataset  -> data/fleurs_sv  (train / validation / test, audio as Arrow files)

The audio is stored as the original file bytes (not decoded) and decoded
with soundfile, which works on every cluster without FFmpeg (the default decoder
of `datasets`, torchcodec, needs FFmpeg and does not load on the Arrhenius GPU nodes).
"""

import argparse
import os

from datasets import Audio, DatasetDict, load_dataset
from huggingface_hub import snapshot_download


def with_bytes(ex):
    # make sure the audio bytes are stored inside the dataset, not a path to a cache file
    a = ex["audio"]
    if a.get("bytes") is None:
        with open(a["path"], "rb") as f:
            a = {"bytes": f.read(), "path": a["path"]}
    return {"audio": a}


def download_audio(args):
    if os.path.isdir(args.out_dir):
        print(args.out_dir, "already exists, not downloading the dataset again")
        return
    keep = ["id", "audio", "transcription", "raw_transcription"]
    out = {}
    for split in ["train", "validation", "test"]:
        ds = load_dataset(args.dataset, args.config, split=split)
        ds = ds.cast_column("audio", Audio(decode=False))
        ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
        out[split] = ds.map(with_bytes)
    out = DatasetDict(out)
    out.save_to_disk(args.out_dir)
    print("Wrote", args.out_dir, {k: len(v) for k, v in out.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="openai/whisper-small.en")
    ap.add_argument("--dataset", type=str, default="google/fleurs")
    ap.add_argument("--config", type=str, default="sv_se", help="FLEURS language code")
    ap.add_argument("--out_dir", type=str, default="data/fleurs_sv")
    ap.add_argument("--skip_model", action="store_true")
    args = ap.parse_args()

    print("HF_HOME =", os.environ.get("HF_HOME", "(not set, using ~/.cache/huggingface)"))

    if not args.skip_model:
        path = snapshot_download(args.model_name)
        print("Model downloaded to", path)

    download_audio(args)


if __name__ == "__main__":
    main()