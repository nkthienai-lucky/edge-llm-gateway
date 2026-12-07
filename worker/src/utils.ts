export const TEXT_ENCODER = new TextEncoder();
export const UTF8_DECODER = new TextDecoder("utf-8");
export const UTF8_DECODER_FATAL = new TextDecoder("utf-8", {
  fatal: true,
  ignoreBOM: false,
});

export const NON_ASCII_RE = /[^\x00-\x7f]/;

let cachedHourBucket = Number.NaN;
let cachedHourIso = "";
let cachedDayIso = "";
let cachedDayCompact = "";

function updateUtcHourCache(tsSec: number): void {
  const safeTs = Number.isFinite(tsSec)
    ? Math.floor(tsSec)
    : Math.floor(Date.now() / 1000);
  const hourBucket = Math.floor(safeTs / 3600);
  if (hourBucket !== cachedHourBucket) {
    const iso = new Date(hourBucket * 3600 * 1000).toISOString();
    cachedHourBucket = hourBucket;
    cachedHourIso = iso.slice(0, 13);
    cachedDayIso = iso.slice(0, 10);
    cachedDayCompact = cachedDayIso.replace(/-/g, "");
  }
}

export function getUtcDayIso(tsSec: number): string {
  updateUtcHourCache(tsSec);
  return cachedDayIso;
}

export function getUtcDayCompact(tsSec: number): string {
  updateUtcHourCache(tsSec);
  return cachedDayCompact;
}

export function getUtcHourBucketIso(tsSec: number): string {
  updateUtcHourCache(tsSec);
  return cachedHourIso;
}

const HEX_TABLE: readonly string[] = Array.from({ length: 256 }, (_, i) =>
  i.toString(16).padStart(2, "0"),
);

/**
 * Converts a byte array to lowercase hex using a precomputed 256-entry lookup table.
 */
export function bytesToHex(bytes: Uint8Array): string {
  let hex = "";
  for (let i = 0; i < bytes.length; i += 1) {
    hex += HEX_TABLE[bytes[i]];
  }
  return hex;
}

/**
 * Normalizes a string to Unicode NFC, skipping `.normalize("NFC")` on pure-ASCII inputs.
 */
export function maybeNormalizeNfc(value: string): string {
  return NON_ASCII_RE.test(value) ? value.normalize("NFC") : value;
}

/**
 * Computes exact UTF-8 byte length without allocating a `Uint8Array`,
 * using an O(1)-check pure-ASCII fast path.
 */
export function utf8ByteLength(str: string): number {
  if (!NON_ASCII_RE.test(str)) {
    return str.length;
  }
  let bytes = 0;
  for (let i = 0; i < str.length; i += 1) {
    const code = str.charCodeAt(i);
    if (code < 0x80) {
      bytes += 1;
    } else if (code < 0x800) {
      bytes += 2;
    } else if (code >= 0xd800 && code <= 0xdbff && i + 1 < str.length) {
      const next = str.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        bytes += 4;
        i += 1;
      } else {
        bytes += 3;
      }
    } else {
      bytes += 3;
    }
  }
  return bytes;
}

/**
 * Combines `Uint8Array` chunks into a single buffer, returning `chunks[0]` zero-copy
 * when only a single chunk was received.
 */
export function combineChunks(
  chunks: Uint8Array[],
  totalBytes: number,
): Uint8Array {
  if (chunks.length === 1 && chunks[0].byteLength === totalBytes) {
    return chunks[0];
  }
  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return combined;
}

/**
 * Inserts an entry into a bounded Map, evicting the oldest key when `maxSize` is reached.
 */
export function setBoundedMapEntry<K, V>(
  map: Map<K, V>,
  key: K,
  value: V,
  maxSize = 32,
): void {
  if (!map.has(key) && map.size >= maxSize) {
    const oldest = map.keys().next();
    if (!oldest.done) {
      map.delete(oldest.value);
    }
  }
  map.set(key, value);
}
