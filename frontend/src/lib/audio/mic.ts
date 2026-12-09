import { downsampleTo16k } from "./downsample";

export interface MicHandle { stop: () => void; rate: number }

/** Opens the microphone and calls onFrame with 100 ms of 16 kHz Int16 PCM at a time. */
export async function startMic(onFrame: (pcm: Int16Array) => void): Promise<MicHandle> {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser cannot access a microphone.");
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/pcm-worklet.js");
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "pcm-tap");
  const frameIn = Math.round(ctx.sampleRate / 10);
  let buf = new Float32Array(0);
  node.port.onmessage = (e: MessageEvent<Float32Array>) => {
    const merged = new Float32Array(buf.length + e.data.length);
    merged.set(buf);
    merged.set(e.data, buf.length);
    buf = merged;
    while (buf.length >= frameIn) {
      onFrame(downsampleTo16k(buf.subarray(0, frameIn), ctx.sampleRate));
      buf = buf.slice(frameIn);
    }
  };
  src.connect(node);
  return {
    rate: ctx.sampleRate,
    stop: () => {
      node.port.onmessage = null;
      src.disconnect();
      node.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      void ctx.close();
    },
  };
}

/** Human-readable reason for a getUserMedia failure. */
export function micErrorText(e: unknown): string {
  const name = (e as { name?: string })?.name;
  if (name === "NotAllowedError") return "Microphone permission was denied. Allow it in the browser's address bar and try again.";
  if (name === "NotFoundError") return "No microphone was found. Connect one and try again.";
  return (e as Error)?.message ?? "The microphone could not be opened.";
}
