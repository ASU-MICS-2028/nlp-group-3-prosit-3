# Fine-tuned Whisper-small

Owner: Interface & Deployment Lead (Eugene), run on 7–8 Dec 2026. Tests the report's recommendation
(fine-tune a pretrained model) on the same training data as the RNN.

AI use: at Eugene's request, Claude (Anthropic) wrote `finetune.py` and `transcribe.py`, launched
the Colab runs and scored the results with `baselines/whisper/analyse_errors.py`.

| Run | What is trained | Settings | Test WER | Term recall |
|---|---|---|---|---|
| `whisper-small-full` | all 244 M weights | AdamW, lr 1e-5, 500 warm-up steps | 0.232 | 0.88 |
| `whisper-small-lora` | LoRA rank 32 on attention q/v (3.5 M weights, 1.4 %) | lr 1e-3, 50 warm-up steps | 0.245 | 0.91 |

Both: one epoch over the train split (56,609 clips up to 30 s), effective batch 32 (16 x 2 gradient
accumulation), bf16, gradient checkpointing, Colab L4 (~1 h 5 min each). Targets are the raw cased
transcripts. Decoded exactly like the zero-shot baseline (greedy, English, 30 s chunks, fp16).

```bash
python baselines/whisper_ft/finetune.py --mode full --epochs 1 --out runs/whisper-small-full
python baselines/whisper_ft/transcribe.py --model runs/whisper-small-full/final --out eval/whisper-small-full-test
python baselines/whisper/analyse_errors.py eval/whisper-small-full-test   # Liza's scoring script, unchanged
```

`results/<run>/breakdown.json` is scored with the normalisation used in the report's Table 3 (before
the unit rule, commit `889ae7a^`); `breakdown_current_normalize.json` with today's `normalize()`.
The two differ by at most 0.003 WER. `train.log` is the raw training output (loss every 50 steps,
dev loss after the epoch, run time). Predictions and weights are not committed. To use a model in
the app, copy its `final/` folder to `checkpoints/<name>/`; `serve.py` lists it automatically.

Check: `transcribe.py` with plain `openai/whisper-small` reproduces the zero-shot baseline
(test WER 0.511 vs 0.512 in `baselines/whisper/results/`, the same 54 repetition loops, 0.339
without loops), so the fine-tuned rows are decoded and scored exactly like the baseline.
