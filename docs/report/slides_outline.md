# Slides: 10-minute outline

Put the GitHub link on slide 1: https://github.com/ASU-MICS-2028/nlp-group-3-prosit-3
Allow about 1 minute per slide. Presenter suggestions are in brackets.

1. **Title.** Ayamra Clinical Dictation, Group 3, GitHub link. [Liza]
2. **The problem.** Doctors spend hours writing notes; speaking is about 3× faster. Ayamra's
   consultant suggested an RNN trained on AfriSpeech-200. [Liza]
3. **What an RNN is (Q1).** One picture: audio frames → GRU reading forwards and backwards →
   letters, with CTC and its "blank" symbol in one sentence. [Henry O]
4. **The data.** 200 h, 67k clips, 120 accents, 13 countries, clinical and general. Bar
   chart by country: Nigeria dominates and Ghana is under 2 %. Licence is
   non-commercial. [Henry K]
5. **What we built.** Pipeline diagram: Hugging Face → log-mel features → BiGRU-CTC (20 M
   parameters) → API server → dictation app. Trained on Colab in 2 h 48 min. [Eugene]
6. **Demo.** The video: dictate a note, review and edit, sign. [Eugene]
7. **Results.** Test WER 0.56, CER 0.23. Clinical 0.52 vs general 0.61. By country: best
   on Kenya and Nigeria, worse on South Africa and Botswana. **Only 1 in 3 medical terms
   correct.** [Liza]
8. **How it compares (Q2).** Bar chart of test WER:
   - our BiGRU 0.56
   - Whisper-small zero-shot (our run) [TBD]
   - published on AfriSpeech: Whisper-large zero-shot 0.31, fine-tuned Whisper-medium 0.22
   - Azure 0.39

   Message: pretraining beats architecture when labelled data is scarce. [Liza]
9. **What we tried to improve it.** SpecAugment gave 0.603 → 0.599 on dev; beam search
   alone gave nothing; language-model decoding was blocked. Lesson: the limit is 173 hours
   of data, not tuning. [Henry O]
10. **Recommendation (Q3).** Don't deploy the RNN. Fine-tune a pretrained model (Whisper
    or MMS) on AfriSpeech plus Ayamra's own dictations. Keep a clinician review before
    signing. [All]
11. **Deploying it responsibly.** Patient privacy laws (Ghana, Nigeria, Kenya),
    in-region or on-premise hosting, the licence, an audit log, EHR integration. [Eugene]
12. **Questions.** Repeat the GitHub link.
