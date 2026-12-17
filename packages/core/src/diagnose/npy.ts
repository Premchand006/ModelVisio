// Minimal reader for NumPy .npy byte streams (format versions 1–3), enough
// for Polygraphy's saved results, which store each array as base64 of the
// bytes np.save writes (allow_pickle=False).
//
// Format: magic "\x93NUMPY", major, minor, header length (uint16 LE for v1,
// uint32 LE for v2/v3), an ASCII Python dict literal
// {'descr': '<f4', 'fortran_order': False, 'shape': (1, 84, 8400), }, then
// the raw data.

export interface NpyArray { dtype: string; shape: number[]; data: Float64Array }

const MAGIC = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59];

export function decodeBase64(b64: string): Uint8Array {
  const bin = atob(b64.replace(/\s+/g, ""));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function half(bits: number): number {
  const s = bits & 0x8000 ? -1 : 1, e = (bits >> 10) & 0x1f, f = bits & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

export function parseNpy(bytes: Uint8Array): NpyArray {
  if (bytes.length < 10 || MAGIC.some((m, i) => bytes[i] !== m)) throw new Error("not a .npy stream");
  const major = bytes[6];
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hlen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  const hstart = major === 1 ? 10 : 12;
  const header = new TextDecoder("latin1").decode(bytes.subarray(hstart, hstart + hlen));
  const descr = /'descr'\s*:\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order'\s*:\s*True/.test(header);
  const shapeStr = /'shape'\s*:\s*\(([^)]*)\)/.exec(header)?.[1] ?? "";
  if (!descr) throw new Error("npy header has no descr");
  if (fortran) throw new Error("Fortran-ordered arrays are not supported");
  const shape = shapeStr.split(",").map((s) => s.trim()).filter(Boolean).map(Number);
  const n = shape.reduce((a, b) => a * b, 1);
  const little = descr[0] !== ">";
  const kind = descr.replace(/^[<>|=]/, "");
  const off = hstart + hlen;
  const out = new Float64Array(n);
  const size = Number(kind.slice(1));
  if (off + n * size > bytes.length) throw new Error("npy data is truncated");
  for (let i = 0; i < n; i++) {
    const p = off + i * size;
    switch (kind) {
      case "f4": out[i] = dv.getFloat32(p, little); break;
      case "f8": out[i] = dv.getFloat64(p, little); break;
      case "f2": out[i] = half(dv.getUint16(p, little)); break;
      case "i1": out[i] = dv.getInt8(p); break;
      case "u1": case "b1": out[i] = dv.getUint8(p); break;
      case "i2": out[i] = dv.getInt16(p, little); break;
      case "u2": out[i] = dv.getUint16(p, little); break;
      case "i4": out[i] = dv.getInt32(p, little); break;
      case "u4": out[i] = dv.getUint32(p, little); break;
      case "i8": out[i] = Number(dv.getBigInt64(p, little)); break;
      case "u8": out[i] = Number(dv.getBigUint64(p, little)); break;
      default: throw new Error(`unsupported npy dtype ${descr}`);
    }
  }
  return { dtype: descr, shape, data: out };
}

/** Cosine similarity of two equal-length arrays; 1 when both are all zero. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  if (na === 0 && nb === 0) return 1;
  if (na === 0 || nb === 0) return 0;
  return dot / Math.sqrt(na * nb);
}
