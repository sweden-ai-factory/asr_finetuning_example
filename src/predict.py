# src/predict.py
"""
Transcribe a split of FLEURS Swedish (default: test) on a single GPU and report the
word error rate (WER). --model_dir is either a model name on the hub (the base model)
or the output folder of train.py (the fine-tuned model).

  python src/predict.py                                                    # base model
  python src/predict.py --model_dir outputs/whisper-small.en_fleurs_sv_arrhenius
"""
import os

# before torch is imported, so forked DataLoader workers do not hang (see src/train.py)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import jiwer  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

from train import Collator, is_multilingual, load_data, normalize  # noqa: E402

T0 = time.time()


def log(msg):
    # flush=True: show the line immediately, also when the output goes to a file or `tee`
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", type=str, default="openai/whisper-small.en")
    p.add_argument("--language", type=str, default="swedish", help="only used for multilingual models")
    p.add_argument("--data_dir", type=str, default="data/fleurs_sv")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--text_column", type=str, default="transcription")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=3,
                   help="DataLoader workers (CPU processes that decode audio + compute log-Mel)")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--out_file", type=str, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"loading model {args.model_dir}")
    processor = WhisperProcessor.from_pretrained(args.model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    model.generation_config.forced_decoder_ids = None
    if is_multilingual(model, args.model_dir):
        model.generation_config.language, model.generation_config.task = args.language, "transcribe"
    model.to(device).eval()

    log(f"loading data {args.data_dir} [{args.split}]")
    ds = load_data(args.data_dir)[args.split]
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    ds = ds.add_column("idx", list(range(len(ds))))
    refs = [str(t) for t in ds[args.text_column]]
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        collate_fn=Collator(processor, args.text_column, model.config.decoder_start_token_id,
                            model.config.max_target_positions),
        num_workers=args.num_workers,  # forked workers; safe thanks to OMP_NUM_THREADS=1 (above)
    )
    log(f"{len(ds)} clips, {len(loader)} batches, {args.num_workers} workers")

    rows = []
    t_batch = time.time()
    for b, batch in enumerate(loader):
        log(f"batch {b}: audio decoded + features ready ({time.time() - t_batch:.1f}s)")
        t_gen = time.time()
        gen = model.generate(
            input_features=batch["input_features"].to(device, torch.bfloat16),
            max_new_tokens=args.max_new_tokens,
        )
        log(f"batch {b}: generated, longest output {gen.shape[1]} tokens ({time.time() - t_gen:.1f}s)")
        preds = processor.batch_decode(gen, skip_special_tokens=True)
        for i, pred in zip(batch["idx"].tolist(), preds):
            rows.append({"reference": refs[i], "prediction": pred.strip()})
        t_batch = time.time()

    wer = jiwer.wer(
        [normalize(r["reference"]) for r in rows],
        [normalize(r["prediction"]) or "<empty>" for r in rows],
    )
    log(f"[{args.model_dir}] {args.split}: WER={100 * wer:.1f}% (n={len(rows)})")
    for r in rows[:5]:
        print(f"    truth: {r['reference']}\n    model: {r['prediction']}", flush=True)

    if args.out_file:
        os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"wrote {args.out_file}")


if __name__ == "__main__":
    main()