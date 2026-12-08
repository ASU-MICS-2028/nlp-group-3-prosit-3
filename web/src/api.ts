// Contract: web/README.md. Empty VITE_API_URL -> mock, so UI work never waits on the model.
export const API = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") || "";

export type Transcript = { text: string; model: string; duration_s: number; latency_ms: number };
export type Health = { ok: boolean; model: string };

export type ModelList = { default: string; models: { id: string; kind: "rnn" | "whisper" }[] };

export const usingMock = !API;

export async function health(): Promise<Health> {
  if (usingMock) return { ok: true, model: "mock" };
  const r = await fetch(`${API}/health`);
  if (!r.ok) throw new Error(`health ${r.status}`);
  return r.json();
}

export async function models(): Promise<ModelList> {
  if (usingMock) return { default: "mock", models: [{ id: "mock", kind: "rnn" }] };
  const r = await fetch(`${API}/models`);
  if (!r.ok) throw new Error(`models ${r.status}`);
  return r.json();
}

const MOCK_LINES = [
  "patient reports fever and headache for three days with mild neck stiffness",
  "blood pressure one forty over ninety pulse ninety two temperature thirty eight point five",
  "start paracetamol one gram eight hourly and review malaria test result in the morning",
];

// XHR rather than fetch: fetch can't report upload progress, and ward networks are slow.
export function transcribe(audio: Blob, model: string, onProgress: (fraction: number) => void): Promise<Transcript> {
  if (usingMock) {
    return new Promise((resolve) => {
      let p = 0;
      const t = setInterval(() => {
        p = Math.min(1, p + 0.2);
        onProgress(p);
        if (p >= 1) {
          clearInterval(t);
          const text = MOCK_LINES[Math.floor(Math.random() * MOCK_LINES.length)];
          setTimeout(() => resolve({ text, model: "mock", duration_s: 4, latency_ms: 900 }), 700);
        }
      }, 120);
    });
  }
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API}/transcribe`);
    xhr.timeout = 300_000; // a Whisper model's first request includes loading it
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      if (xhr.status === 200) resolve(JSON.parse(xhr.responseText));
      else reject(new Error(xhr.status === 400 ? "The recording couldn't be read." : `Server error ${xhr.status}.`));
    };
    xhr.onerror = () => reject(new Error("No connection to the transcription server."));
    xhr.ontimeout = () => reject(new Error("The server took too long to answer."));
    const form = new FormData();
    form.append("audio", audio, "dictation.webm");
    form.append("model", model);
    xhr.send(form);
  });
}
