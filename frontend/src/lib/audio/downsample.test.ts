import { describe, expect, it } from "vitest";
import { downsampleTo16k } from "./downsample";

function sine(freq: number, rate: number, n: number, amp = 0.5) {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = amp * Math.sin((2 * Math.PI * freq * i) / rate);
  return a;
}

function dominantFreq(x: Int16Array, rate: number) {
  let best = 0, bestF = 0;
  for (let f = 100; f <= 4000; f += 50) {
    let re = 0, im = 0;
    for (let i = 0; i < x.length; i++) {
      re += x[i] * Math.cos((2 * Math.PI * f * i) / rate);
      im += x[i] * Math.sin((2 * Math.PI * f * i) / rate);
    }
    const m = re * re + im * im;
    if (m > best) { best = m; bestF = f; }
  }
  return bestF;
}

describe("downsampleTo16k", () => {
  it("48 kHz -> 16 kHz keeps length ratio and pitch", () => {
    const out = downsampleTo16k(sine(1000, 48000, 4800), 48000);
    expect(out.length).toBe(1600);
    expect(dominantFreq(out, 16000)).toBe(1000);
  });
  it("44.1 kHz -> 16 kHz", () => {
    const out = downsampleTo16k(sine(1000, 44100, 4410), 44100);
    expect(out.length).toBe(Math.round((4410 * 16000) / 44100));
    expect(dominantFreq(out, 16000)).toBe(1000);
  });
  it("clips to Int16", () => {
    const out = downsampleTo16k(new Float32Array(480).fill(2), 48000);
    expect(Math.max(...out)).toBe(32767);
  });
  it("16 kHz passes through", () => {
    expect(downsampleTo16k(sine(500, 16000, 160), 16000).length).toBe(160);
  });
});
