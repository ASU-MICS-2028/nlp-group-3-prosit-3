import { useCallback, useEffect, useRef, useState } from "react";

// MediaRecorder + a live input level for the meter. Audio stays in memory only.
export function useRecorder() {
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [level, setLevel] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const rec = useRef<MediaRecorder | null>(null);
  const stopTimers = useRef<() => void>(() => {});

  const start = useCallback(async () => {
    setError(null);
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch {
      setError("Microphone access was blocked. Allow it in the browser settings.");
      return;
    }
    const ctx = new AudioContext();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    ctx.createMediaStreamSource(stream).connect(analyser);
    const buf = new Uint8Array(analyser.fftSize);
    let raf = 0;
    const tick = () => {
      analyser.getByteTimeDomainData(buf);
      let peak = 0;
      for (const v of buf) peak = Math.max(peak, Math.abs(v - 128));
      setLevel(Math.min(1, peak / 64));
      raf = requestAnimationFrame(tick);
    };
    tick();
    const t0 = Date.now();
    const clock = setInterval(() => setSeconds(Math.floor((Date.now() - t0) / 1000)), 250);
    stopTimers.current = () => {
      cancelAnimationFrame(raf);
      clearInterval(clock);
      ctx.close();
      stream.getTracks().forEach((t) => t.stop());
      setLevel(0);
    };

    const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"].find((m) => MediaRecorder.isTypeSupported(m));
    rec.current = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    rec.current.start();
    setSeconds(0);
    setRecording(true);
  }, []);

  const stop = useCallback(
    () =>
      new Promise<Blob>((resolve) => {
        const r = rec.current;
        if (!r) return;
        const chunks: Blob[] = [];
        r.ondataavailable = (e) => chunks.push(e.data);
        r.onstop = () => resolve(new Blob(chunks, { type: r.mimeType }));
        r.stop();
        stopTimers.current();
        setRecording(false);
      }),
    [],
  );

  useEffect(() => () => stopTimers.current(), []);
  return { recording, seconds, level, error, start, stop };
}
