# Report draft: sections from the build (Eugene)

For Liza to merge into the ACL report. Citation keys match `references.bib`.
Evaluation outputs (report.json, predictions.jsonl, worst50.csv) are in `ayamra/eval/` on Drive.

---

## 2 Background and related work

### 2.1 Recurrent neural networks for speech (Q1)

A recurrent neural network (RNN) reads a sequence one step at a time and carries a hidden
state, a vector that summarises everything it has read so far. For speech, each step is a
short frame of audio (here 10 ms), and the hidden state lets the network use earlier sounds
to interpret the current one. Plain RNNs struggle to keep information across many steps,
because gradients shrink or explode as they are multiplied through time
(Bengio et al., 1994). Gated cells fix most of this: the LSTM (Hochreiter and Schmidhuber,
1997) and the simpler GRU (Cho et al., 2014) learn when to keep, update or forget parts of
the state. A bidirectional RNN (Schuster and Paliwal, 1997) runs one RNN forwards and one
backwards and joins their outputs, so every frame sees both past and future context. That
suits dictation, where the whole utterance is available before the text is needed.

An RNN alone does not solve speech recognition, because we know the transcript of a clip
but not which frames correspond to which letters. Connectionist Temporal Classification
(CTC; Graves et al., 2006) removes the need for that alignment. The network outputs a
probability over characters plus a special *blank* for every frame. A transcript is read off
by merging repeated characters and dropping blanks, and the CTC loss sums the probability
of every frame-level path that collapses to the correct transcript. Graves et al. (2013)
showed deep bidirectional LSTMs with CTC working on phoneme recognition, and Deep Speech
(Hannun et al., 2014) and Deep Speech 2 (Amodei et al., 2016) scaled the recipe to
end-to-end English and Mandarin recognition. The best Deep Speech 2 English model has three
2-D convolution layers and seven bidirectional recurrent layers (about 100 M parameters),
was trained on 11,940 hours of labelled speech, and reached 5.33 % WER on LibriSpeech
test-clean (humans: 5.83 %). Deep Speech 2 compared simple recurrent units with GRUs; our
system follows its recipe at a smaller scale with GRUs.

### 2.2 Are RNNs the best approach? (Q2)

**For RNNs.** They are simple, small (our model has 20 M parameters) and fast at
inference on a CPU, and a character-level CTC model can spell words it has never seen,
such as new drug names. A unidirectional variant can stream text as the doctor speaks.

**Against RNNs.**
- *Data hunger.* Deep Speech 2 needed about 12,000 hours of labelled audio. We have 173.
- *Speed of training.* RNNs process frames one after another, so training parallelises
  poorly on GPUs.
- *Spelling.* CTC treats each output letter as independent of the others given the audio,
  so without a language model it produces phonetically plausible misspellings. In Deep
  Speech 2, adding a 5-gram language model cut English WER by 36–48 % relative.

**What came after Deep Speech 2.** Table 1 summarises the main approaches.

| Approach | Example | Key idea | Reported result |
|---|---|---|---|
| RNN + CTC | Deep Speech 2 (Amodei et al., 2016) | Conv + bidirectional RNN, CTC loss, n-gram LM | LibriSpeech test-clean / other 5.33 / 13.25 % with 11,940 h |
| Attention encoder–decoder | Listen, Attend and Spell (Chan et al., 2016) | The decoder conditions each letter on the previous ones | Removes CTC's independence assumption |
| Conformer | Gulati et al. (2020) | Self-attention plus convolution; parallel training | 2.1 / 4.3 % without LM, 1.9 / 3.9 % with LM; 2.7 / 6.3 % at only 10 M parameters |
| Self-supervised pretraining | wav2vec 2.0 (Baevski et al., 2020) | Learn from unlabelled audio, fine-tune with CTC | 4.8 / 8.2 % with only **10 minutes** of labels (53k h unlabelled) |
| Large weakly supervised | Whisper (Radford et al., 2023) | 680,000 h of multilingual web audio | Competitive zero-shot, no fine-tuning |
| Massively multilingual | MMS (Pratap et al., 2023) | wav2vec 2.0 pretraining over 1,406 languages | Half Whisper's WER on 54 FLEURS languages |

Table 1: Main ASR approaches since Deep Speech 2. LibriSpeech figures are WER on
test-clean / test-other, as reported in each paper.

Two points matter for Ayamra.
- At *equal data*, attention-based encoders beat recurrent ones. A 10 M-parameter Conformer
  outperforms the 100 M-parameter Deep Speech 2 on LibriSpeech.
- With *little labelled data*, pretraining matters far more than architecture: wav2vec 2.0
  with 10 minutes of labels beats Deep Speech 2 with 11,940 hours.

Recurrence itself is not obsolete. State-space models such as Mamba (Gu and Dao, 2023)
revive recurrent computation in a form that trains in parallel. But plain RNNs trained from
scratch are no longer competitive.

**Evidence on AfriSpeech itself.** Olatunji et al. (2023) benchmarked pretrained and
commercial systems on the AfriSpeech test set (their Table 4).
- *Zero-shot open models:* Whisper-large scored 0.306 WER, Whisper-small 0.391 and
  wav2vec2-XLSR-53-English 0.576. Models trained only on read Western English did worst:
  wav2vec2-large-960h scored 0.717.
- *Commercial APIs:* Azure 0.391, AWS 0.442, GCP 0.578.
- *Fine-tuned on AfriSpeech:* Whisper-medium reached 0.216 and wav2vec2-XLSR 0.293.
- *Domain gap:* every zero-shot model did worse on clinical than general speech, for
  example Whisper-large 0.375 vs 0.240. Fine-tuning on AfriSpeech closed most of that gap.

Our from-scratch BiGRU scores 0.564 on our copy of the test split. That beats
English-only wav2vec2 models zero-shot, but is far behind Whisper zero-shot and almost
three times the WER of fine-tuned Whisper-medium. Normalisation and the exact test clips
differ slightly between their setup and ours, so we compare at the level of rough size,
not decimal places.

**Why accents matter here.** Olatunji et al. (2023) built AfriSpeech-200 precisely because
models trained on Western English degrade on African-accented and clinical speech. The
dataset has about 200 hours from 2,463 speakers covering 120 accents in 13 countries, with
clinical and general domains. It is small by modern ASR standards, which favours methods
that transfer from pretraining.

### 2.3 Basis for our design choices

| Choice | Basis |
|---|---|
| Conv front end + bidirectional recurrent layers + CTC | Deep Speech 2 (Amodei et al., 2016) |
| CTC loss, greedy decoding | Graves et al. (2006) |
| GRU cells | Cho et al. (2014); Deep Speech 2 compared GRUs with simple RNNs |
| Bidirectional | Schuster and Paliwal (1997) |
| Character outputs | Deep Speech (Hannun et al., 2014); handles unseen drug names |
| 80-band log-mel, 25 ms / 10 ms | Standard ASR front end, also used by Whisper; Deep Speech 2 used spectrograms |
| Gradient clipping | Pascanu et al. (2013) |
| AdamW, one-cycle learning rate | Loshchilov and Hutter (2019); Smith and Topin (2019). Deep Speech 2 used SGD with momentum |
| SpecAugment | Park et al. (2019); shorter time masks than theirs, and 8 fine-tuning epochs, not training from scratch |
| Beam search + n-gram LM | Deep Speech 2; KenLM (Heafield, 2011) |
| Per-accent / per-country WER | Follows Olatunji et al. (2023) |
| **Our own engineering choices** | 20 s training cap (GPU memory), per-clip feature normalisation, medical-term recall as a safety metric, fine-tuning bigru-v2 from bigru-v1 to save compute |

---

## 3 Method

**Data.** We used `evie-8/afrispeech-200`, an open Parquet copy of AfriSpeech-200 approved
by our lecturer (the official release is gated). It has 67,364 clips: train 57,819 clips /
172.9 h, dev 3,227 / 8.7 h, test 6,318 / 18.6 h. We used the full dataset, not a
subset. Clips longer than 20 s (5,092 train clips, 8.8 %) were left out of training for GPU
memory, but every test clip is scored.

**Features.** Audio is mixed to mono and resampled from 44.1 to 16 kHz. We compute 80-band
log-mel spectrograms with 25 ms windows every 10 ms (100 frames per second), then normalise
each band to zero mean and unit variance within the clip, which reduces the effect of
microphone loudness.

**Text.** Transcripts are lowercased, accents are stripped, numbers are written out as
words ("2" becomes "two"), and other symbols become spaces. The output vocabulary is 29
symbols: the CTC blank, space, a–z and the apostrophe. Reference and hypothesis text go
through the same normalisation before scoring, for both the RNN and Whisper.

**Model.** The model is Deep Speech 2 style (Amodei et al., 2016) and has 20.0 M parameters.
- *Front end:* two 2-D convolution layers with batch norm and clipped ReLU. They halve the
  time axis twice, so 100 frames per second become 25 (0.25 M parameters).
- *Encoder:* a 4-layer bidirectional GRU with 512 units per direction (19.7 M parameters).
- *Output:* layer norm, then a linear layer to the 29 symbols, then log-softmax.

The model is trained with the CTC loss (blank = 0).

**Decoding.** We use two decoders:
- *Greedy:* take the most likely symbol per frame, merge repeats and drop blanks.
- *Beam search:* a beam of 64. We built a 4-gram word language model with KenLM (Heafield,
  2011) from the training transcripts. 11 % of test sentences (680 of 6,318) and 12 % of
  dev sentences also appear in the training text, so LM gains here would slightly
  overstate gains on real dictations. We could not complete LM-weighted decoding: the
  KenLM and flashlight decoder bindings would not install on the Python 3.13 runtime in
  our compute environment. We report beam search without an LM. Adding the LM is the
  first item of future work.

**Regularisation (bigru-v2).** bigru-v1 overfit: training loss fell to about 0.1 while dev
WER stayed flat from epoch 21. For bigru-v2 we fine-tuned bigru-v1 with SpecAugment
(Park et al., 2019): two frequency masks up to 27 bands wide and two time masks up to 0.5 s
per clip. We also raised dropout from 0.1 to 0.3.

---

## 4 Implementation and training

All training ran on Google Colab Pro, with features and checkpoints on Google Drive.
- *Feature extraction:* one run streams the dataset from Hugging Face over 11 parallel
  workers and writes 12 GB of float16 features (about 5 minutes).
- *Training setup:* AdamW with a one-cycle learning-rate schedule (peak 5e-4), batch 32,
  gradient clipping at 400.
- *Resuming:* each epoch writes a resumable checkpoint, so a Colab disconnect costs at
  most one epoch. A resume refuses to continue if the config has changed.

| Run | Setup | Hardware | Time | Compute units | Dev WER (greedy) |
|---|---|---|---|---|---|
| bigru-v1 | from scratch, 30 epochs | A100 | 2 h 48 min | ~23 | 0.603 |
| bigru-v2 | v1 + SpecAugment, dropout 0.3, 8 epochs | L4 | ~1 h | ~3 | 0.599 |

Dev WER for bigru-v1 fell from 0.99 after epoch 1 to 0.77 at epoch 7, 0.66 at epoch 16
and 0.603 at epoch 30.

The code is a small Python package (`ayamra_asr`): data preparation, model, training,
decoding, metrics, evaluation and serving. It has CPU unit tests covering every stage,
including resume and the API.

---

## 5 Evaluation

We report the following metrics on the **test** split, with the same normalisation for
every system:
- **WER** and **CER** (character error rate).
- **WER by domain** (clinical vs general), **by country**, **by gender** and **by accent**
  (15 most frequent accents).
- **Medical-term recall:** the share of terms from `configs/medical_terms.txt` that appear
  in a reference and also appear in the hypothesis. This is a patient-safety proxy, since
  "fifteen" vs "fifty" milligrams matters more than a dropped "the".
- **Real-time factor and latency:** batch-1 latency on a laptop CPU for the RNN; GPU for
  Whisper.
- **Training cost** in compute units.

| System | Decoding | Test WER | CER | Clinical WER | General WER | Term recall | CPU latency (median) |
|---|---|---|---|---|---|---|---|
| bigru-v1 | greedy | 0.564 | 0.232 | 0.523 | 0.610 | 0.29 | 148 ms |
| bigru-v1 | beam 64, no LM | 0.564 | 0.234 | 0.517 | 0.616 | 0.30 | 176 ms |
| bigru-v2 | greedy | 0.565 | 0.229 | 0.518 | 0.617 | 0.31 | 142 ms |
| bigru-v2 | beam 64, no LM | 0.564 | 0.227 | 0.510 | 0.625 | 0.33 | 106 ms |
| Whisper-small | zero-shot | | | | | | |

Test set: 6,318 clips, 18.6 h. Latency is per request on a CPU, with a median clip of
about 5 s. The real-time factor on an L4 GPU is about 0.0002.

**Findings so far (bigru-v1, greedy).**
- *Clinical speech is easier than general speech* (0.52 vs 0.61). This is likely because
  clinical prompts reuse a narrower vocabulary while general-domain text (for example news)
  is open-ended. We have not tested this.
- *By country:* Kenya 0.54 (636 clips), Nigeria 0.56 (4,826), Ghana 0.58 (116),
  South Africa 0.63 (523), Botswana 0.65 (102). The model is best where training data is
  plentiful. Ghanaian speech, Ayamra's home market, is under 2 % of test clips.
- *By gender:* female 0.54, male 0.59.
- *Medical-term recall is only 0.29–0.33.* Two in three medical terms are lost, which is
  the clearest sign this model is not safe for clinical use without review.
- *Regularisation barely helped.* SpecAugment and dropout 0.3 lowered dev WER from 0.603 to
  0.599 and test CER from 0.232 to 0.227, with test WER unchanged. Beam search without a
  language model gives nothing, because the model's character errors are confident, not
  near-ties.
- *Long clips are worse.* Clips over 20 s, which the model never saw in training, score
  0.611 against 0.555 for the rest. The worst test clip is 5 minutes of audio with a
  one-sentence transcript, a labelling mismatch in the dataset.

**Findings (Whisper-small, zero-shot).** *Draft (Liza): numbers marked [full run] come
from the full test run. The figures in brackets are from a 200-clip quick check (Igbo,
Setswana and siSwati speakers only), so they are indicative only.*
- *Whisper zero-shot is far ahead of the RNN:* test WER [full run] against 0.564
  (quick check: 0.286). This matches Olatunji et al. (2023), who report 0.391 for
  Whisper-small zero-shot on AfriSpeech.
- *Clinical is harder for Whisper, the opposite of the RNN:* clinical [full run] vs general
  [full run] (quick check: 0.312 vs 0.269). Whisper has never seen these drug names and
  abbreviations in context. The RNN was trained on the same clinical prompts, so it has
  seen them.
- *Latency:* 556 ms median per request on a T4 GPU, against about 106–150 ms for the RNN on a
  laptop CPU. Whisper is more accurate but needs a GPU to be fast enough.

### 5.1 Error analysis

We read the 50 worst clips per system (`worst50.csv`, by utterance WER) and counted
patterns across all predictions. Most of Whisper's errors fall into five groups. Only the
first two are real recognition errors.

1. **Drug names, doses and clinical shorthand.** "Duloxetine 20 mg PO QHS" became "DuLock's
   1620mg PoQHS", and "continue labetalol drip for goal SBP 180" became an unrelated
   sentence. A dose error like "20" becoming "1620" is the patient-safety risk that
   medical-term recall is meant to catch. References containing digits score WER
   [full run] (quick check: 0.31, n = 47).
2. **Hallucination.** On a few clips Whisper writes a fluent sentence unrelated to the
   audio. For example, a reference about a letter to a senator became "Michael Hooper
   regularly speaks about…". This is a known Whisper failure mode (Radford et al., 2023)
   and the most dangerous one in a clinical note, because the output reads as correct.
   [full run: count clips where the hypothesis is much longer than the reference]
3. **Spoken punctuation, a scoring artefact.** AfriSpeech speakers read punctuation aloud
   ("full stop", "comma", "slash"), but the references contain the symbol. Whisper
   transcribes what it hears, so "…the inferior margin of the liver, full stop" counts as
   extra words. This affects 82 of 200 quick-check hypotheses, and removing these words
   lowers WER from 0.286 to 0.227. The RNN does not make this mistake, because it was trained
   on the references and learned to say nothing for spoken punctuation. For a fair
   comparison we report both numbers. In a real product this is a feature: dictation
   software is expected to turn "full stop" into ".".
   [full run: WER with spoken punctuation removed]
4. **Spelled-out abbreviations, a scoring artefact.** "PERRL" comes out as "P-E-R-R-L" and
   "IVPN" as "I-V-P-N". After normalisation these become separate letters and count as
   several errors, even though a clinician would read them as correct.
5. **Errors in the references.** Some references are themselves wrong, for example
   "Itshead fundususuallyprojectsslightlybeyondthe inferior margin of the liver" with
   the spaces missing, or a 5-minute clip with a one-sentence transcript (see the RNN
   findings). These inflate WER for every system equally.

**What this means for Ayamra.** Artefacts 3–5 make Whisper look worse than it is. Errors 1–2
are what matter clinically, and they argue for the same safeguards whichever model is
used: fine-tuning on clinical speech, a clinical vocabulary or language model, highlighting
drug names and numbers for review, and a mandatory review-and-sign step before any note
is filed.

---

## 6 Deployment

**Prototype.** A FastAPI service (`serve.py`) loads a checkpoint and exposes
`POST /transcribe`.
- *Input:* any audio format the browser records. ffmpeg decodes it to 16 kHz mono.
- *Output:* the text, the model name, the audio duration and the processing latency.
- On a laptop CPU, the RNN transcribes a 5-second clip in about 100 ms, so no GPU is
  needed to serve it.

The web app (React + TypeScript) follows the clinician's workflow:
1. Dictate into one note section at a time (presenting complaint, history, examination,
   plan, medication), with a live level meter.
2. Review and edit the transcript.
3. Sign the note, which locks it.

The app works on a phone browser.

**What production would need.**
- *Privacy and data residency:* real dictations are health data under Ghana's Data
  Protection Act (2012), Nigeria's NDPA (2023) and Kenya's DPA (2019). Hosting must be in
  a compliant region or on hospital premises, with encryption in transit and at rest. A
  consumer notebook service is not acceptable for patient audio.
- *Licence:* AfriSpeech-200 is CC BY-NC-SA 4.0. A model trained on it cannot be used
  commercially in a paying hospital network without permission from Intron Health.
- *Safety:* clinicians must review every transcript before signing; the UI enforces this.
  An audit log should record who dictated, edited and signed each note. Drug names and
  doses should be highlighted, or checked against a formulary.
- *Integration:* the signed note should be written to the hospital's EHR (for example
  through HL7 FHIR), with single sign-on for clinicians.
- *Model:* see Section 7. A fine-tuned pretrained model is likely to need a GPU or a
  quantised CPU build, which changes the serving cost.
