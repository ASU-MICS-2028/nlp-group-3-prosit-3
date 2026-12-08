import { useEffect, useRef, useState } from "react";
import { health, models, transcribe, usingMock, type ModelList, type Transcript } from "./api";
import { useRecorder } from "./useRecorder";
import Compare from "./Compare";

const SECTIONS = ["Presenting complaint", "History", "Examination", "Plan", "Medication"] as const;
type Section = (typeof SECTIONS)[number];
type Upload = { state: "idle" } | { state: "sending"; progress: number } | { state: "failed"; message: string; blob: Blob };

const clock = (s: number) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;

export default function App() {
  const [notes, setNotes] = useState<Record<Section, string>>(
    () => Object.fromEntries(SECTIONS.map((s) => [s, ""])) as Record<Section, string>,
  );
  const [active, setActive] = useState<Section>("Presenting complaint");
  const [upload, setUpload] = useState<Upload>({ state: "idle" });
  const [last, setLast] = useState<Transcript | null>(null);
  const [model, setModel] = useState<string>("…");
  const [patient, setPatient] = useState("");
  const [clinician, setClinician] = useState("");
  const [signedAt, setSignedAt] = useState<Date | null>(null);
  const [confirming, setConfirming] = useState(false);
  const rec = useRecorder();
  const fields = useRef<Partial<Record<Section, HTMLTextAreaElement | null>>>({});

  const [choices, setChoices] = useState<ModelList["models"]>([]);
  const [view, setView] = useState<"note" | "compare">("note");

  useEffect(() => {
    health().then((h) => setModel(h.ok ? h.model : `${h.model} (no checkpoint)`)).catch(() => setModel("offline"));
    models().then((m) => setChoices(m.models)).catch(() => setChoices([]));
  }, []);

  const send = async (blob: Blob, section: Section) => {
    setUpload({ state: "sending", progress: 0 });
    try {
      const t = await transcribe(blob, model, (progress) => setUpload({ state: "sending", progress }));
      setLast(t);
      setNotes((n) => ({ ...n, [section]: n[section] ? `${n[section].trimEnd()} ${t.text}` : t.text }));
      setUpload({ state: "idle" });
      setTimeout(() => fields.current[section]?.focus(), 0); // straight into review
    } catch (e) {
      setUpload({ state: "failed", message: (e as Error).message, blob });
    }
  };

  const toggle = async () => {
    if (rec.recording) send(await rec.stop(), active);
    else rec.start();
  };

  const signed = signedAt !== null;
  const busy = upload.state === "sending";
  const filled = SECTIONS.filter((s) => notes[s].trim()).length;
  const canSign = filled > 0 && clinician.trim() && !rec.recording && !busy;

  const startNew = () => {
    setNotes(Object.fromEntries(SECTIONS.map((s) => [s, ""])) as Record<Section, string>);
    setPatient(""); setSignedAt(null); setLast(null); setActive("Presenting complaint"); setConfirming(false);
  };

  return (
    <div className={`app ${rec.recording ? "is-recording" : ""} ${view === "compare" ? "wide" : ""}`}>
      <header className="masthead">
        <div className="brand">
          <span className="mark" aria-hidden>Ay</span>
          <div>
            <h1>Ayamra Dictation</h1>
            <p className="status">
              <span className={`dot ${model === "offline" ? "bad" : ""}`} />
              model{" "}
              {choices.length > 1 ? (
                <select className="model-pick" value={model} onChange={(e) => setModel(e.target.value)}
                        disabled={rec.recording || busy} aria-label="Speech recognition model">
                  {choices.map((c) => (
                    <option key={c.id} value={c.id}>{c.id} ({c.kind === "rnn" ? "BiGRU-CTC" : "Whisper"})</option>
                  ))}
                </select>
              ) : (
                <b>{model}</b>
              )}
              {usingMock && <em> · demo mode</em>}
            </p>
          </div>
        </div>
        {!usingMock && choices.length > 1 && (
          <div className="views" role="group" aria-label="View">
            <button aria-pressed={view === "note"} onClick={() => setView("note")} disabled={rec.recording || busy}>Note</button>
            <button aria-pressed={view === "compare"} onClick={() => setView("compare")} disabled={rec.recording || busy}>Compare</button>
          </div>
        )}
        {view === "note" && (
          <label className="patient">
            <span>Patient</span>
            <input value={patient} onChange={(e) => setPatient(e.target.value)} placeholder="Name or folder no." disabled={signed} />
          </label>
        )}
      </header>

      {view === "compare" ? (
        <Compare choices={choices} />
      ) : (
      <>
      <main className="chart">
        {SECTIONS.map((s, i) => (
          <section
            key={s}
            className={`entry ${active === s ? "active" : ""} ${notes[s].trim() ? "has-text" : ""}`}
            style={{ animationDelay: `${i * 60}ms` }}
            onClick={() => !signed && !rec.recording && setActive(s)}
          >
            <div className="entry-head">
              <span className="num">{String(i + 1).padStart(2, "0")}</span>
              <h2>{s}</h2>
              {active === s && !signed && <span className="target">{rec.recording ? "● recording here" : "dictating here"}</span>}
            </div>
            <textarea
              ref={(el) => { fields.current[s] = el; }}
              value={notes[s]}
              onChange={(e) => setNotes((n) => ({ ...n, [s]: e.target.value }))}
              onFocus={() => !rec.recording && setActive(s)}
              placeholder={active === s ? "Tap the button and speak. You can edit the text afterwards." : "—"}
              readOnly={signed}
              rows={notes[s] ? Math.min(8, Math.ceil(notes[s].length / 38) + 1) : 2}
              aria-label={s}
            />
          </section>
        ))}

        {signed ? (
          <div className="stamp" role="status">
            <div className="stamp-inner">
              <span>Signed</span>
              <b>{clinician}</b>
              <time>{signedAt!.toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}</time>
            </div>
            <button className="ghost" onClick={startNew}>Start a new note</button>
          </div>
        ) : (
          <div className="signoff">
            <label>
              <span>Clinician</span>
              <input value={clinician} onChange={(e) => setClinician(e.target.value)} placeholder="Your name" />
            </label>
            {confirming ? (
              <div className="confirm">
                <p>I have read and corrected this transcript. It is ready to file.</p>
                <div>
                  <button className="ghost" onClick={() => setConfirming(false)}>Keep editing</button>
                  <button className="primary" onClick={() => { setSignedAt(new Date()); setConfirming(false); }}>Sign note</button>
                </div>
              </div>
            ) : (
              <button className="primary" disabled={!canSign} onClick={() => setConfirming(true)}>
                Review &amp; sign
              </button>
            )}
            <p className="hint">Nothing is filed until you sign. Machine transcripts make mistakes, so check doses and drug names.</p>
          </div>
        )}
      </main>

      {!signed && (
        <footer className="dock">
          <div className="readout">
            {rec.recording ? (
              <>
                <span className="time">{clock(rec.seconds)}</span>
                <span className="meter" aria-hidden>
                  {Array.from({ length: 14 }, (_, i) => (
                    <i key={i} style={{ opacity: rec.level * 14 > i ? 1 : 0.15 }} />
                  ))}
                </span>
              </>
            ) : busy ? (
              <span className="sending">
                Transcribing…
                <span className="bar"><i style={{ width: `${Math.round((upload as { progress: number }).progress * 100)}%` }} /></span>
              </span>
            ) : upload.state === "failed" ? (
              <span className="failed">
                {upload.message}
                <button className="ghost small" onClick={() => send(upload.blob, active)}>Retry</button>
              </span>
            ) : rec.error ? (
              <span className="failed">{rec.error}</span>
            ) : last ? (
              <span className="meta">last: {last.model} · {last.duration_s.toFixed(1)} s audio · {last.latency_ms} ms</span>
            ) : (
              <span className="meta">into <b>{active}</b></span>
            )}
          </div>
          <button
            className="rec"
            onClick={toggle}
            disabled={busy}
            aria-pressed={rec.recording}
            aria-label={rec.recording ? "Stop and transcribe" : `Start dictating into ${active}`}
          >
            <span className="rec-core" />
          </button>
        </footer>
      )}
      </>
      )}
    </div>
  );
}
