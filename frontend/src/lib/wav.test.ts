import { describe, expect, it } from "vitest";
import { encodeWav } from "./wav";

async function view(blob: Blob) {
  return new DataView(await blob.arrayBuffer());
}
const str = (v: DataView, off: number, n: number) =>
  String.fromCharCode(...Array.from({ length: n }, (_, i) => v.getUint8(off + i)));

describe("encodeWav", () => {
  it("writes a 16-bit mono PCM header", async () => {
    const pcm = new Int16Array([1, -2, 3, 32767, -32768]);
    const v = await view(encodeWav(pcm));
    expect(str(v, 0, 4)).toBe("RIFF");
    expect(str(v, 8, 4)).toBe("WAVE");
    expect(v.getUint16(22, true)).toBe(1); // channels
    expect(v.getUint32(24, true)).toBe(16000);
    expect(v.getUint16(34, true)).toBe(16);
    expect(str(v, 36, 4)).toBe("data");
    expect(v.getUint32(40, true)).toBe(2 * pcm.length);
    expect(v.byteLength).toBe(44 + 2 * pcm.length);
  });

  it("stores samples little-endian after the header", async () => {
    const v = await view(encodeWav(new Int16Array([-2, 300]), 8000));
    expect(v.getUint32(24, true)).toBe(8000);
    expect(v.getInt16(44, true)).toBe(-2);
    expect(v.getInt16(46, true)).toBe(300);
  });
});
