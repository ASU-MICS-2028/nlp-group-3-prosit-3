import { useState } from "react";
import type { ModelList } from "./api";
import { useStream, type StreamMessage } from "./useStream";

// Four panes, one model each, all fed from the same microphone stream.
const PREFERRED = ["bigru-v1", "whisper-small", "whisper-small-full", "whisper-small-lora"];
const PANES = 4;

type Phrase = { text: string; latency_ms: number; audio_s: number };

function startingPanes(choices: ModelList["models"]): string[] {
  const ids = choices.map((c) => c.id);
  const panes: string[] = [];
  for (const id of PREFERRED) if (ids.includes(id) && panes.length < PANES) panes.push(id);
  for (const id of ids) if (!panes.includes(id) && panes.length < PANES) panes.push(id);
  return panes;
}

export default function Compare({ choices }: { choices: ModelList["models"] }) {
  const [panes, setPanes] = useState<string[]>(() => startingPanes(choices));
  const [phrases, setPhrases] = useState<Record<string, Record<number, Phrase>>>({});
  const [drafts, setDrafts] = useState<Record<string, { id: number; text: string }>>({});
  const [status, setStatus] = useState<"idle" | "loading" | "live" | "finishing">("idle");
  const [serverError, setServerError] = useState<string | null>(null);

  const onMessage = (m: StreamMessage) => {
    if (m.type === "ready") setStatus("live");
    else if (m.type === "draft") setDrafts((d) => ({ ...d, [m.model]: { id: m.id, text: m.text } }));
    else if (m.type === "phrase")
      setPhrases((p) => ({ ...p, [m.model]: { ...p[m.model], [m.id]: { text: m.text, latency_ms: m.latency_ms, audio_s: m.audio_s } } }));
    else if (m.type === "done") setStatus("idle");
    else if (m.type === "error") { setServerError(m.message); setStatus("idle"); }
  };
  const stream = useStream(onMessage);

  const toggle = () => {
    if (status === "idle") {
      setServerError(null);
      setStatus("loading");
      stream.start([...new Set(panes)]);
    } else {
      stream.stop();
      setStatus("finishing");
    }
  };

  const clear = () => { setPhrases({}); setDrafts({}); };
  const lastId = Math.max(-1, ...Object.values(phrases).flatMap((p) => Object.keys(p).map(Number)));
  const kind = (id: string) => choices.find((c) => c.id === id)?.kind;
  const error = stream.error ?? serverError;

  return (
    <main className="compare">
      <div className="compare-grid">
        {panes.map((model, i) => {
          const done = phrases[model] ?? {};
          const ids = Object.keys(done).map(Number).sort((a, b) => a - b);
          const latencies = ids.map((id) => done[id].latency_ms);
          const mean = latencies.length ? Math.round(latencies.reduce((a, b) => a + b, 0) / latencies.length) : null;
          const draft = drafts[model];
          const waiting = lastId - (ids.length ? ids[ids.length - 1] : -1);
          return (
            <section key={i} className="pane" style={{ animationDelay: `${i * 60}ms` }}>
              <header>
                <select className="model-pick" value={model} disabled={status !== "idle"}
                        onChange={(e) => setPanes((p) => p.map((old, j) => (j === i ? e.target.value : old)))}
                        aria-label={`Model for pane ${i + 1}`}>
                  {choices.map((c) => <option key={c.id} value={c.id}>{c.id}</option>)}
                </select>
                <span className="pane-kind">{kind(model) === "rnn" ? "BiGRU-CTC" : "Whisper"}</span>
                <span className="pane-lag">{mean === null ? "—" : `${mean} ms / phrase`}</span>
              </header>
              <div className="pane-text" aria-live="polite">
                {ids.map((id) => (
                  <span key={id} className="phrase" title={`${done[id].audio_s} s audio · ${done[id].latency_ms} ms`}>
                    {done[id].text}{" "}
                  </span>
                ))}
                {draft && !(draft.id in done) && <span className="draft">{draft.text}</span>}
                {waiting > 0 && <span className="pending">transcribing {waiting} phrase{waiting > 1 ? "s" : ""}…</span>}
                {!ids.length && !draft && waiting <= 0 && <span className="empty">Text appears here after each pause.</span>}
              </div>
            </section>
          );
        })}
      </div>

      <footer className="dock">
        <div className="readout">
          {error ? (
            <span className="failed">{error}</span>
          ) : status === "loading" ? (
            <span className="meta">Loading models…</span>
          ) : status === "live" ? (
            <span className="meter" aria-hidden>
              {Array.from({ length: 14 }, (_, k) => <i key={k} style={{ opacity: stream.level * 14 > k ? 1 : 0.15 }} />)}
            </span>
          ) : status === "finishing" ? (
            <span className="meta">Finishing the last phrase…</span>
          ) : (
            <span className="meta">
              Speak, pause between phrases. <button className="ghost small" onClick={clear}>Clear</button>
            </span>
          )}
        </div>
        <button className="rec" onClick={toggle} disabled={status === "loading" || status === "finishing"}
                aria-pressed={status === "live"} aria-label={status === "live" ? "Stop" : "Start live comparison"}>
          <span className="rec-core" />
        </button>
      </footer>
    </main>
  );
}
