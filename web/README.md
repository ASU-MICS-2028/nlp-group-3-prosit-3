# Dictation UI

```bash
cd web && npm install
npm run dev                  # http://localhost:5173, uses a built-in mock until VITE_API_URL is set
cp .env.example .env.local   # then: VITE_API_URL=http://localhost:8000 (the local API, see docs/colab.md)
npm run build                # type-check + production build
```

Built: one screen with patient + clinician fields, five note sections (tap one to dictate into
it), record → transcribe → text lands in that section for editing, upload progress, retry on
failure, a confirm-then-sign step that locks the note, light/dark themes. Nothing is stored in
the browser. Not built yet: the compare view (needs the Whisper baseline).


Owner: **Interface & Deployment Lead**. Vite + React + TypeScript, plain CSS.

## Screens

1. **Dictate**: big record button, live timer and input-level meter. Recording uses
   `MediaRecorder` (webm/opus) and posts to `POST /transcribe` on the local API
   (`src/ayamra_asr/serve.py`). Show a clear "transcribing…" state.
2. **Review & edit**: the transcript goes into an editable text area. The doctor fixes
   errors and then signs. Nothing is "filed" without an explicit sign. This is the
   human-in-the-loop safety step and the strongest UX point to present.
3. **Note template**: simple sections (Presenting complaint, History, Examination,
   Plan, Medication). The doctor can dictate into one section at a time.
4. **Compare (demo only)**: same audio through the RNN and the Whisper baseline side by
   side, with latency. Helps Ayamra understand the trade-off.

## Contract with the backend

```http
POST {VITE_API_URL}/transcribe   multipart/form-data, field "audio"
200 -> { "text": "...", "model": "bigru-v1", "duration_s": 6.2, "latency_ms": 840 }
GET  {VITE_API_URL}/health      -> { "ok": true, "model": "bigru-v1" }
```

Until the model is trained, build against a mock that returns a fixed transcript
after a delay, so UI work never waits on training.

## UX requirements to keep in mind

- Works on a phone in a ward (large touch targets, poor network: show upload progress, allow retry).
- Low-confidence or medical words could be highlighted for review (stretch goal).
- No audio or notes stored in the browser beyond the current session (patient privacy).
