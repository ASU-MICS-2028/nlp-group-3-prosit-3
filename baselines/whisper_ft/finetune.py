"""Fine-tune Whisper-small on the AfriSpeech-200 train split, fully or with LoRA.

    python baselines/whisper_ft/finetune.py --mode full --out /content/runs/whisper-small-full
    python baselines/whisper_ft/finetune.py --mode lora --out /content/runs/whisper-small-lora

Targets are the raw transcripts (cased, with punctuation and digits), as in Olatunji et al. (2023).
Scoring later applies the same normalize() as every other system.
The final model (LoRA weights merged in) is saved to <out>/final for transcribe.py.
"""
import argparse

import torch
from datasets import Audio, load_dataset
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                          WhisperProcessor)

BASE = "openai/whisper-small"
DATASET = "evie-8/afrispeech-200"
MAX_SECONDS = 30  # Whisper's input window; longer training clips are left out
MAX_LABEL_TOKENS = 448  # Whisper's decoder limit

# Settings per mode. Full: the Hugging Face Whisper fine-tuning recipe.
# LoRA: the PEFT Whisper recipe (rank 32 on the attention query and value projections).
SETTINGS = {
    "full": {"lr": 1e-5, "warmup": 500},
    "lora": {"lr": 1e-3, "warmup": 50},
}


def keep_clip(transcript, duration):
    """Train only on clips with text that fit in Whisper's 30 s window."""
    if not transcript or not transcript.strip():
        return False
    if duration is None:
        return False
    return duration <= MAX_SECONDS


def make_transform(processor):
    """Turn a batch of rows into log-mel inputs and token labels (runs in the DataLoader workers)."""
    def transform(batch):
        arrays = []
        for audio in batch["audio"]:
            arrays.append(audio["array"])
        features = processor.feature_extractor(arrays, sampling_rate=16_000).input_features
        labels = processor.tokenizer(batch["transcript"]).input_ids
        return {"input_features": features, "labels": labels}
    return transform


class Collator:
    """Stack the log-mel inputs; pad the labels and mark the padding with -100 so the loss skips it."""

    def __init__(self, processor, start_token):
        self.processor = processor
        self.start_token = start_token

    def __call__(self, rows):
        inputs = []
        labels = []
        for row in rows:
            inputs.append({"input_features": row["input_features"]})
            labels.append({"input_ids": row["labels"][:MAX_LABEL_TOKENS]})
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        padded = self.processor.tokenizer.pad(labels, return_tensors="pt")
        ids = padded["input_ids"].masked_fill(padded["attention_mask"].ne(1), -100)
        # The model adds the start token itself, so drop it from the labels if the tokenizer added it.
        if (ids[:, 0] == self.start_token).all():
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


def load_split(split, processor):
    ds = load_dataset(DATASET, split=split)
    ds = ds.filter(keep_clip, input_columns=["transcript", "duration"], num_proc=8)
    ds = ds.cast_column("audio", Audio(sampling_rate=16_000))
    return ds.with_transform(make_transform(processor))


def main(a):
    processor = WhisperProcessor.from_pretrained(BASE, language="english", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE, attn_implementation="sdpa")
    model.generation_config.language = "english"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    if a.mode == "lora":
        from peft import LoraConfig, get_peft_model
        lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
                          target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()

    train = load_split("train", processor)
    dev = load_split("dev", processor)
    print(f"train clips: {len(train)}, dev clips: {len(dev)}", flush=True)

    settings = SETTINGS[a.mode]
    args = Seq2SeqTrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,  # effective batch = batch x accum
        learning_rate=settings["lr"],
        warmup_steps=settings["warmup"],
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,  # -1 = use epochs; a small number for a smoke test
        lr_scheduler_type="linear",
        bf16=True,
        gradient_checkpointing=True,  # recompute activations in the backward pass to fit in GPU memory
        gradient_checkpointing_kwargs={"use_reentrant": False},  # also works with LoRA
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=50,
        dataloader_num_workers=a.workers,
        remove_unused_columns=False,  # the transform needs the raw audio column
        label_names=["labels"],
        report_to=[],
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train, eval_dataset=dev,
                             data_collator=Collator(processor, model.config.decoder_start_token_id))
    trainer.train()

    if a.mode == "lora":
        model = model.merge_and_unload()  # fold the adapters into the weights for plain inference
    model.save_pretrained(f"{a.out}/final")
    processor.save_pretrained(f"{a.out}/final")
    print("saved", f"{a.out}/final", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["full", "lora"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--max_steps", type=int, default=-1)
    main(p.parse_args())
