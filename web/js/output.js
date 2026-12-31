'use strict';
// 求解結果 → 音符清單（含左右平衡）→ 坐在礦車上聽到的立體聲試聽
/** 左右對稱的兩格增益相同，對調不改變單聲道的解；逐對決定方向，讓兩耳在 12 個頻帶、約 1/4 秒內能量相等 */
async function balance(gpu, bank, hall, board) {
  const { T, J, P } = board, B = 12, sp = new Spectral(gpu, 2048, HOP, melBank(B, 80, 9000)), c = chain(bank.map(b => b.wave)), E = (await sp.analyse(c.y)).E, len = bank.map((_, k) => c.at[k + 1] - c.at[k]), N = (T + Math.max(...len) + 1) * B;
  const D = new Float64Array(N), S = new Float64Array(N), pairs = [];
  hall.slots.forEach((slots, t) => {
    const at = new Map(); slots.forEach((s, j) => at.set(`${s.x},${s.y},${s.z}`, j));
    slots.forEach((s, j) => {
      if (s.z < 0) return; const i = at.get(`${s.x},${s.y},${-s.z}`), ks = [P[t * J + j], P[t * J + i]]; if (ks[0] < 0 && ks[1] < 0) return;
      const d = [s.r ** 2 - s.l ** 2, s.l ** 2 - s.r ** 2], e = s.r ** 2 + s.l ** 2, n = Math.max(...ks.map(k => k < 0 ? 0 : len[k])), v = new Float64Array(n * B);
      ks.forEach((k, h) => { if (k >= 0) for (let u = 0; u < len[k] * B; u++) { const w = E[c.at[k] * B + u]; v[u] += d[h] * w; S[t * B + u] += e * w; } });
      for (let u = 0; u < v.length; u++) D[t * B + u] += v[u]; pairs.push([t, j, i, v, 1]);
    });
  });
  // 先沿時間平滑（約 5 tick）再比大小：耳朵不會在意單一 tick 的左右差
  let top = 0; for (const v of S) if (v > top) top = v; const inv = S.map(v => v > 1e-9 * top ? 1 / (v + 1e-5 * top) ** 1.77 : 0);
  for (let pass = 0; pass < 6; pass++) { let flips = 0; for (const p of pairs) { const o = p[0] * B, v = p[3], s = p[4]; let g = 0; for (let u = 0; u < v.length; u++) { const d = s * v[u]; g += (d * d - d * D[o + u]) * inv[o + u]; } if (g < 0) { for (let u = 0; u < v.length; u++) D[o + u] -= 2 * s * v[u]; p[4] = -s; flips++; } } if (!flips) break; await breathe(); }
  for (const [t, j, i, , s] of pairs) if (s < 0) { const a = t * J + j, b = t * J + i;[P[a], P[b]] = [P[b], P[a]]; }
}

const listNotes = (bank, hall, { P, J, T }) => { const o = []; for (let t = 0; t < T; t++) hall.slots[t].forEach((s, j) => { const k = P[t * J + j]; if (k >= 0) o.push({ tick: t, x: s.x, y: s.y, z: s.z, seg: s.seg, instrument: bank[k].instrument, note: bank[k].note }); }); return o; };

/** 立體聲試聽（24 kHz）。不是遊戲錄音，但距離、聲像、客戶端時序都照遊戲算 */
async function preview(gpu, bank, hall, { P, J, T }) {
  const syn = new Synth(gpu, bank.map(b => b.wave), T, HOP, 4096, 28800), pos = timing(T, rng(7)), out = []; syn.place(pos);
  for (const side of ['l', 'r']) { const X = new Float32Array(T * syn.K); hall.slots.forEach((q, t) => q.forEach((s, j) => { const k = P[t * J + j]; if (k >= 0) X[t * syn.K + k] += s[side]; })); syn.load(X); gpu.run([syn.renderJob]); out.push((await gpu.read(syn.x)).slice(4096, 4096 + T * HOP + 24000)); }
  syn.free(); return out;
}
/** [左, 右] → 16 位元 WAV；回傳 { blob, loud }，loud = 99.5% 的 10 ms 片段不超過的峰值（用來建議遊戲音量，不讓單一瞬間決定） */
function wav(ch, rate = FS) {
  let peak = 1e-9; for (const y of ch) for (const v of y) if (Math.abs(v) > peak) peak = Math.abs(v);
  const top = []; for (const y of ch) for (let i = 0; i < y.length; i += rate / 100) { let m = 0; for (let j = i; j < i + rate / 100 && j < y.length; j++) m = Math.max(m, Math.abs(y[j])); top.push(m); }
  const n = ch[0].length, b = new DataView(new ArrayBuffer(44 + n * 4)), s = (at, t) => { for (let i = 0; i < t.length; i++) b.setUint8(at + i, t.charCodeAt(i)); };
  s(0, 'RIFF'); b.setUint32(4, 36 + n * 4, true); s(8, 'WAVEfmt '); b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 2, true); b.setUint32(24, rate, true); b.setUint32(28, rate * 4, true); b.setUint16(32, 4, true); b.setUint16(34, 16, true); s(36, 'data'); b.setUint32(40, n * 4, true);
  for (let i = 0, o = 44; i < n; i++) for (const y of ch) { b.setInt16(o, y[i] / peak * 31000, true); o += 2; }
  return { blob: new Blob([b.buffer], { type: 'audio/wav' }), loud: percentile(top, 99.5) };
}
Object.assign(globalThis, { balance, listNotes, preview, wav });
