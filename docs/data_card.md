# Data card: AfriSpeech-200 (as used by Ayamra ASR, Group 3)

Owner: Henry Kofi Brandoh (Data & Features Lead)

## Source

- **Dataset:** AfriSpeech-200 (Olatunji et al., 2023, *TACL*): read speech in English by African
  speakers, covering clinical and general domains.
- **Copy used:** the open Parquet copy [`evie-8/afrispeech-200`](https://huggingface.co/datasets/evie-8/afrispeech-200),
  approved by our lecturer, because access to the official `intronhealth/afrispeech-200` is gated.
- **Columns:** `audio`, `transcript`, `accent`, `country`, `domain`, `gender`, `age_group`, `duration`, `speaker_id`.

## Size and splits

| Split | Clips | Hours |
|---|---|---|
| train | 57,819 | 172.9 |
| dev | 3,227 | 8.7 |
| test | 6,318 | 18.6 |
| **total** | **67,364** | **~200** |

All three splits were turned into 80-band log-mel features (`ayamra_asr.data.prepare --subset all`).
These are stored on the team Drive (`ayamra/features/`, about 12 GB).

## Who is in it (train split)

Counted by `notebooks/01_explore.ipynb` (cell 3, run on Kaggle) and recounted on 7 Dec 2026 by
reading only the metadata columns of all 28 train Parquet files.

- **Country (57,819 clips):** Nigeria 39,591 (68%), Kenya 7,345, South Africa 6,364, Ghana 1,676,
  Botswana 1,150, Uganda 834, Rwanda 438, US 199, Turkey 66, Malawi 59, Zimbabwe 5, missing 92.
- **Ghana:** 1,676 clips (2.9%), 4.3 h. Accents: Twi 1,315, Akan (Fante) 230, Akan 131.
  Domain: clinical 1,037 (62%), general 639.
- **Long clips:** 5,092 clips (8.8%) are over 20 s and are left out of training.

## Who is in it (test split)

- **Country:** Nigeria 4,826 (76%), Kenya 636, South Africa 523, Ghana 116, Botswana 102,
  Uganda 68, others under 25 each.
- **Accents:** more than 100 accent labels (Yoruba 648, Swahili 521, Igbo 355, Hausa 196, Zulu 175, ...).
  Labels are free text, so there are duplicates such as "zulu" / "isizulu" and "urhobo" / "urobo".
- **Domain:** clinical 3,606 (57%), general 2,712 (43%).
- **Gender:** female 3,327, male 2,908, other 83.
- **Age group:** 19-25: 3,398; 26-40: 1,581; 41-55: 1,058; under 18: 104; 56+: 43; unknown: 134.

## Imbalance

- **Nigeria dominates.** Most clips are Nigerian, so the models mostly learn Nigerian-accented English.
- **Ghana is small.** Ghana is under 2% of the test set (116 clips). Any Ghana-only WER is an
  uncertain estimate, which matters because Ayamra's hospitals may be in Ghana.
- **Accents differ a lot.** Whisper-small zero-shot WER ranges from about 25% (Swahili, Zulu)
  to over 70% (Yoruba, Bini). For rare accents, a few clips decide the number.

## Licence

**CC BY-NC-SA 4.0**: non-commercial use only. Derived work must use the same licence and credit
the authors. A research prototype is fine, but Ayamra could not deploy a model trained on this
data commercially without a separate agreement.

## Cleaning (`src/ayamra_asr/data/text.py`, `normalize()`)

The same `normalize()` cleans the training targets and **both sides** of every score (the correct
transcript and the model output). This keeps the RNN and Whisper comparison fair.

Steps:
1. Strip accents (café → cafe) and lowercase.
2. **Join dotted letters:** "B.P." → "bp", "p.m." → "pm". This is new: Whisper writes "B.P." while
   transcripts write "BP".
3. **Write out dosage units:** "15mg" → "fifteen milligrams", and the same for ml, kg, mcg and g. This is new.
4. Numbers → words ("2" → "two"); every other symbol → space.

Effect on Whisper-small zero-shot test WER: 51.16% → 50.37%. This is our own count; the official
re-score with `metrics.py` is pending. The model is unchanged; the scoring is fairer.

We do **not** expand clinical abbreviations ("BP" → "blood pressure"). Speakers read them aloud as
letters ("bee pee"), so expanding them would give the model a target that does not match the audio.

## Known issues

- **Transcript typos from copied text:** words glued together ("mightincrease", "viralreplication")
  and dropped letters ("efcacy" for "efficacy"). A correct model is marked wrong on these words.
- **Mixed formats:** abbreviations in capitals and lower case, with and without dots. Some notes are
  written entirely in capitals ("TABLET, ORAL ..."). Dotted abbreviations are now handled; ordinals
  ("28th") and shorthand ("W/O" for "without") are not yet normalised.
- **Long clips:** some clips are very long with short transcripts (one is about 5 minutes with a single
  sentence). Training drops clips over 20 s (`max_seconds: 20` in `configs/rnn_base.yaml`), which
  removes 5,092 train clips. Evaluation keeps every clip, so test results include long clips the
  model never trained on.
- **Hallucination on some accents:** Whisper's WER is above 100% for a few accents (Kanuri 304%,
  Gerawa 407%). WER can go above 100% when the model adds many words that were not said.
- **Read speech, not dictation:** speakers read prepared text. Real doctors dictating in a ward
  will be faster, noisier and less fluent, so real-world WER is likely to be higher.

## Citation

Olatunji, T., et al. (2023). AfriSpeech-200: Pan-African accented speech dataset for clinical and
general domain ASR. *Transactions of the Association for Computational Linguistics*.
