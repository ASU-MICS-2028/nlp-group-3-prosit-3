import { useCallback, useEffect, useRef, useState } from "react";
import { API } from "./api";

// Streams the microphone to WS /stream as 16 kHz int16 pieces of 100 ms. Contract: serve.py.
export type StreamMessage =
  | { type: "ready"; models: string[] }
  | { type: "draft"; id: number; model: string; text: string }
  | { type: "phrase"; id: number; model: string; text: string; audio_s: number; latency_ms: number }
  | { type: "done" }
  | { type: "error"; message: string };

const RATE = 16_000;
const PIECE = 1_600; // 100 ms at 16 kHz

// Runs on the audio thread and hands each block of samples to the page.
const WORKLET = `
registerProcessor("tap", class extends AudioWorkletProcessor {
  process(inputs) {
    if (inputs[0][0]) this.port.postMessage(inputs[0][0].slice(0));
    return true;
  }
});`;

export function useStream(onMessage: (m: StreamMessage) => void) {
  const [live, setLive] = useState(false);
  const [level, setLevel] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const stopAudio = useRef<() => void>(() => {});
  const socket = useRef<WebSocket | null>(null);
  const handler = useRef(onMessage);
  handler.current = onMessage;

  const start = useCallback(async (models: string[]) => {
    setError(null);
    let mic: MediaStream;
    try {
      mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch {
      setError("Microphone access was blocked. Allow it in the browser settings.");
      return;
    }
    const ws = new WebSocket(`${API.replace(/^http/, "ws")}/stream?models=${encodeURIComponent(models.join(","))}`);
    ws.binaryType = "arraybuffer";
    socket.current = ws;
    ws.onmessage = (e) => handler.current(JSON.parse(e.data));
    ws.onerror = () => setError("No connection to the transcription server.");
    ws.onclose = () => { socket.current = null; };

    // The browser picks its own sample rate (often 48 kHz); convert to 16 kHz here.
    const ctx = new AudioContext();
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
    await ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const tap = new AudioWorkletNode(ctx, "tap");
    ctx.createMediaStreamSource(mic).connect(tap);

    const step = ctx.sampleRate / RATE; // source samples per output sample
    let pending = new Float32Array(0);
    tap.port.onmessage = (e: MessageEvent<Float32Array>) => {
      const joined = new Float32Array(pending.length + e.data.length);
      joined.set(pending);
      joined.set(e.data, pending.length);
      pending = joined;
      const needed = Math.ceil(PIECE * step) + 1;
      while (pending.length >= needed) {
        const out = new Int16Array(PIECE);
        let peak = 0;
        for (let i = 0; i < PIECE; i++) {
          const pos = i * step; // linear interpolation between neighbouring source samples
          const j = Math.floor(pos);
          const v = pending[j] + (pending[j + 1] - pending[j]) * (pos - j);
          out[i] = Math.max(-1, Math.min(1, v)) * 32767;
          peak = Math.max(peak, Math.abs(v));
        }
        pending = pending.slice(Math.round(PIECE * step));
        setLevel(Math.min(1, peak * 2));
        if (ws.readyState === WebSocket.OPEN) ws.send(out.buffer);
      }
    };
    stopAudio.current = () => {
      tap.port.onmessage = null;
      ctx.close();
      mic.getTracks().forEach((t) => t.stop());
      setLevel(0);
    };
    setLive(true);
  }, []);

  // Stop the microphone; the socket stays open until the server says "done".
  const stop = useCallback(() => {
    stopAudio.current();
    stopAudio.current = () => {};
    if (socket.current?.readyState === WebSocket.OPEN) socket.current.send("end");
    setLive(false);
  }, []);

  useEffect(() => () => { stopAudio.current(); socket.current?.close(); }, []);
  return { live, level, error, start, stop };
}
