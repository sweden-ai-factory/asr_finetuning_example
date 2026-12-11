# src/train.py
"""
Fine-tuning of Whisper (speech recognition) on Swedish FLEURS, multi-GPU via HF accelerate.
Full fine-tuning (all weights), fp32 weights with bf16 autocast.

Default model: openai/whisper-small.en, an English-only model that we teach Swedish.
With a multilingual model (e.g. openai/whisper-small) the language token is set to
--language and the model only has to get better at a language it already knows.

Follows the recipe of https://huggingface.co/blog/fine-tune-whisper (processor,
log-Mel features, label preparation, WER), with our own training loop.

Expects the model in the HF cache and the dataset in data/fleurs_sv
(run tools/prefetch.py on a node with internet first).
"""
import os

# Must happen BEFORE torch is imported. GNU OpenMP (torch's CPU threading) does not survive
# fork(): if the main process has started OpenMP threads, a forked DataLoader worker that
# runs a multi-threaded torch op (here: the Mel-filter matmul in the Whisper feature
# extractor) waits forever for threads that do not exist in the copy. With one OpenMP
# thread no pool is created, so forked workers are safe. The main process only drives
# the GPU, so it does not need CPU threads. Override by setting OMP_NUM_THREADS yourself.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import jiwer
import numpy as np
import soundfile as sf
import torch
from accelerate import Accelerator
from datasets import Audio, load_from_disk
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    get_linear_schedule_with_warmup,
)

SAMPLING_RATE = 16000  # Whisper expects 16 kHz mono audio


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize(s: str) -> str:
    # lower-case, drop punctuation and extra spaces, so WER counts words, not commas
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return " ".join(s.split())


def load_audio(a) -> np.ndarray:
    """Decode the stored audio bytes with soundfile -> mono float32 at 16 kHz."""
    data = a.get("bytes")
    if data is None:
        with open(a["path"], "rb") as f:
            data = f.read()
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SAMPLING_RATE:
        # simple linear resampling; fine for a demo, use a proper resampler for real data
        n = int(round(len(wav) * SAMPLING_RATE / sr))
        wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)
    return wav


def load_data(data_dir: str):
    """Audio dataset written by tools/prefetch.py; audio stays as bytes, decoded in the Collator."""
    return load_from_disk(data_dir).cast_column("audio", Audio(decode=False))


def is_multilingual(model, model_name: str) -> bool:
    return bool(getattr(model.generation_config, "is_multilingual", not model_name.endswith(".en")))


class Collator:
    """
    Turns a list of examples into model inputs. Audio decoding and the log-Mel
    spectrogram happen here, i.e. in the DataLoader workers on the CPU, so
    --num_workers and --cpus-per-task set how fast batches are produced.

    input_features: (batch, 80, 3000) log-Mel spectrogram, every clip padded to 30 s
    labels:         token ids of the transcript, padding = -100 (ignored by the loss)
    """

    def __init__(self, processor, text_column: str, decoder_start_token_id: int, max_label_length: int):
        self.processor = processor
        self.text_column = text_column
        self.decoder_start_token_id = decoder_start_token_id
        self.max_label_length = max_label_length

    def __call__(self, batch):
        audio = [load_audio(ex["audio"]) for ex in batch]
        feats = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLING_RATE, return_tensors="pt"
        ).input_features

        tok = self.processor.tokenizer
        enc = tok(
            [str(ex[self.text_column]) for ex in batch],
            padding=True,
            truncation=True,
            max_length=self.max_label_length,
            return_tensors="pt",
        )
        labels = enc["input_ids"].masked_fill(enc["attention_mask"].ne(1), -100)
        # The tokenizer puts <|startoftranscript|> first; the model adds it again
        # itself when it shifts the labels into decoder inputs, so drop it here.
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]

        out = {"input_features": feats, "labels": labels}
        if "idx" in batch[0]:
            out["idx"] = torch.tensor([int(ex["idx"]) for ex in batch])
        return out


@torch.no_grad()
def evaluate(model, loader, refs, processor, accelerator, max_new_tokens):
    """Validation loss + word error rate (WER) of the generated transcripts, over all GPUs."""
    model.eval()
    gen_model = accelerator.unwrap_model(model)
    losses, errors, ref_words, examples = [], [], [], []
    for batch in loader:
        idx = batch.pop("idx")
        n = batch["input_features"].shape[0]
        # gather_for_metrics collects from all processes and drops the samples that
        # accelerate duplicated to fill the last batch.
        loss = model(**batch).loss
        losses.append(accelerator.gather_for_metrics(loss.repeat(n)))

        with accelerator.autocast():
            gen = gen_model.generate(input_features=batch["input_features"], max_new_tokens=max_new_tokens)
        preds = processor.batch_decode(gen, skip_special_tokens=True)
        err, nref = [], []
        for p, i in zip(preds, idx.tolist()):
            r = normalize(str(refs[i]))
            out = jiwer.process_words(r, normalize(p) or "<empty>")
            err.append(out.substitutions + out.deletions + out.insertions)
            nref.append(len(r.split()))
            if len(examples) < 3:
                examples.append((str(refs[i]), p.strip()))
        e, w = accelerator.gather_for_metrics(
            (torch.tensor(err, device=idx.device), torch.tensor(nref, device=idx.device))
        )
        errors.append(e.cpu())
        ref_words.append(w.cpu())

    errors, ref_words = torch.cat(errors), torch.cat(ref_words)
    res = {
        "val_loss": torch.cat(losses).float().mean().item(),
        "wer": errors.sum().item() / max(1, ref_words.sum().item()),
        "n": len(errors),
    }
    model.train()
    return res, examples


def main():
    t_script = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="openai/whisper-small.en")
    p.add_argument("--language", type=str, default="swedish", help="only used for multilingual models")
    p.add_argument("--data_dir", type=str, default="data/fleurs_sv", help="dataset written by tools/prefetch.py")
    p.add_argument("--text_column", type=str, default="transcription")
    p.add_argument("--output_dir", type=str, default="outputs/whisper-small.en_fleurs_sv")
    p.add_argument("--per_device_batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=3,
                   help="DataLoader workers per GPU (CPU processes that decode audio + compute log-Mel)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--gradient_checkpointing", action="store_true", help="less memory, slower")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_eval_samples", type=int, default=None)
    p.add_argument("--mlflow", action="store_true",
                   help="record parameters and metrics with MLflow (needs: pip install mlflow)")
    p.add_argument("--mlflow_experiment", type=str, default="asr_finetuning")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    accelerator = Accelerator(
        mixed_precision="bf16" if args.bf16 else "no",
        gradient_accumulation_steps=args.grad_accum_steps,
    )
    is_main = accelerator.is_main_process
    if not is_main:
        # only one process should talk
        import transformers

        transformers.utils.logging.set_verbosity_error()

    torch.backends.cuda.matmul.allow_tf32 = True

    if is_main:
        print(f"Processes (GPUs): {accelerator.num_processes} | device: {accelerator.device}")
        print(f"Args: {vars(args)}")

    # MLflow: only the main process records. Without MLFLOW_TRACKING_URI set, runs go to a
    # SQLite file mlflow.db in the folder the job was started from (no server needed).
    mlf = None
    if args.mlflow and is_main:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment(args.mlflow_experiment)
        mlflow.start_run(run_name=os.path.basename(args.output_dir.rstrip("/")))
        mlflow.log_params({**vars(args), "num_gpus": accelerator.num_processes})
        print(f"MLflow: runs stored in {mlflow.get_tracking_uri()} (experiment '{args.mlflow_experiment}')")
        mlf = mlflow
        
    # ---------------- model ----------------
    processor = WhisperProcessor.from_pretrained(args.model_name)
    # fp32 weights; with --bf16 the forward/backward run in bf16 autocast
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=torch.float32)
    multilingual = is_multilingual(model, args.model_name)
    gc = model.generation_config
    gc.forced_decoder_ids = None  # deprecated mechanism, the prefix is set below / by generate()
    if multilingual:
        # labels start with <|startoftranscript|><|sv|><|transcribe|><|notimestamps|>
        processor.tokenizer.set_prefix_tokens(language=args.language, task="transcribe")
        gc.language, gc.task = args.language, "transcribe"
    # English-only models have no language/task tokens:
    # labels start with <|startoftranscript|><|notimestamps|>
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if is_main:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Model: {args.model_name} | multilingual: {multilingual} | parameters: {n_params / 1e6:.0f}M")

    # ---------------- data ----------------
    dataset = load_data(args.data_dir)
    train_ds, val_ds = dataset["train"], dataset["validation"]
    if args.max_train_samples:
        train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
    if args.max_eval_samples:
        val_ds = val_ds.select(range(min(args.max_eval_samples, len(val_ds))))
    val_ds = val_ds.add_column("idx", list(range(len(val_ds))))
    val_refs = [str(t) for t in val_ds[args.text_column]]
    if is_main:
        print(f"Train samples: {len(train_ds)} | val samples: {len(val_ds)} | workers per GPU: {args.num_workers}")

    collator = Collator(
        processor, args.text_column, model.config.decoder_start_token_id, model.config.max_target_positions
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.per_device_batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=True,
        num_workers=args.num_workers,  # forked workers; safe thanks to OMP_NUM_THREADS=1 (top of file)
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
    )

    # ---------------- optimizer ----------------
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    # len(train_loader) is still the single-process length here. After prepare()
    # each process sees 1/num_processes of the batches, and the prepared scheduler
    # steps num_processes times per optimizer step, so this stays consistent.
    total_steps = (len(train_loader) * args.epochs) // args.grad_accum_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )
    eff_bs = args.per_device_batch_size * accelerator.num_processes * args.grad_accum_steps
    if is_main:
        print(f"Steps per epoch: {len(train_loader)} | effective batch size: {eff_bs}")

    history = []

    def run_eval(tag, eval_step):
        t0 = time.time()
        res, examples = evaluate(model, val_loader, val_refs, processor, accelerator, args.max_new_tokens)
        if is_main:
            ppl = math.exp(res["val_loss"]) if res["val_loss"] < 30 else float("inf")
            print(
                f"[{tag}] val_loss={res['val_loss']:.4f} ppl={ppl:.2f} | WER={100 * res['wer']:.1f}% "
                f"(n={res['n']}, {time.time() - t0:.0f}s)"
            )
            for ref, pred in examples:
                print(f"    truth: {ref}\n    model: {pred}")
            history.append({"stage": tag, **res})
            if mlf:
                mlf.log_metrics({"val_loss": res["val_loss"], "val_wer": res["wer"]}, step=eval_step)

    # ---------------- train ----------------
    run_eval("before training", 0)
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        t_epoch = time.time()
        t_data, t_last = 0.0, time.time()
        for step, batch in enumerate(train_loader):
            t_data += time.time() - t_last  # time spent waiting for the DataLoader
            with accelerator.accumulate(model):
                loss = model(**batch).loss
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if is_main and step % args.log_every == 0:
                seen = (step + 1) * args.per_device_batch_size * accelerator.num_processes
                speed = seen / (time.time() - t_epoch)
                print(
                    f"Epoch {epoch} Step {step}/{len(train_loader)} | loss {loss.item():.4f} "
                    f"| lr {scheduler.get_last_lr()[0]:.2e} "
                    f"| {speed:.1f} samples/s "
                    f"| waiting for data {100 * t_data / (time.time() - t_epoch):.0f}%"
                )
                if mlf:
                    mlf.log_metrics(
                        {"train_loss": loss.item(), "lr": scheduler.get_last_lr()[0], "samples_per_s": speed},
                        step=epoch * len(train_loader) + step,
                    )
            t_last = time.time()
        if is_main:
            print(f"Epoch {epoch} training took {time.time() - t_epoch:.0f}s")
        run_eval(f"epoch {epoch}", epoch + 1)

        # Save after every epoch: if the job hits the time limit you keep the last one.
        accelerator.wait_for_everyone()
        if is_main:
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.generation_config = gc
            unwrapped.save_pretrained(args.output_dir)
            processor.save_pretrained(args.output_dir)
            with open(os.path.join(args.output_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)

    if is_main:
        train_min = (time.time() - t_start) / 60
        total_h = (time.time() - t_script) / 3600
        gpu_hours = total_h * accelerator.num_processes
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"Total training time: {train_min:.1f} min")
        print(f"Peak GPU memory (GPU 0): {peak_gb:.1f} GB")
        # what this run cost, e.g. to estimate the hours for an allocation
        print(f"GPU-hours used: {gpu_hours:.2f} ({accelerator.num_processes} GPU(s) x {total_h * 60:.1f} min)")
        print("Training finished. Model saved to:", args.output_dir)
        if mlf:
            mlf.log_metrics({"train_minutes": train_min, "gpu_hours": gpu_hours, "peak_gpu_mem_gb": peak_gb})
            mlf.log_artifact(os.path.join(args.output_dir, "history.json"))
            mlf.end_run()

    # clean shutdown of the multi-GPU communication (avoids an NCCL warning at exit)
    accelerator.wait_for_everyone()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()