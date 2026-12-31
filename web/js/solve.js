'use strict';
// 求解：目標波形 → 每個 tick 要響哪些音符盒、放在哪一格。整首歌是同一個最佳化問題。
//   起始解：能量域非負矩陣分解（NMF）        求解：可微分渲染 + 聽覺誤差的梯度，聲道與格子用「價格」控制
//   定案：依重要性挑音 → 放進音量最接近的格子；後半段直接用放好之後的真實音量算誤差
const VOICES = 215, PER_TICK = 80, GAIN = -2.6;            // 同時發聲上限、每 tick 上限、ln(目標波形 ÷ 遊戲增益)

/** librosa（Slaney）mel 濾波器 */
function melBank(n, fmin, fmax) {
  const m = f => f < 1000 ? f * 3 / 200 : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27), h = v => v < 15 ? v * 200 / 3 : 1000 * Math.exp((v - 15) * Math.log(6.4) / 27);
  const e = Array.from({ length: n + 2 }, (_, i) => h(m(fmin) + (m(fmax) - m(fmin)) * i / (n + 1)));
  return Array.from({ length: n }, (_, i) => ({ fc: e[i + 1], w: f => Math.max(Math.min((f - e[i]) / (e[i + 1] - e[i]), (e[i + 2] - f) / (e[i + 2] - e[i + 1])), 0) * 2 / (e[i + 2] - e[i]) }));
}

/** 所有音色頭尾相接成一條訊號，一次做完頻譜分析 */
function chain(waves, tail = 2048) {
  const at = []; let n = 0;
  for (const w of waves) { at.push(n); n += Math.ceil((w.length + tail) / HOP) + 1; }
  const y = new Float32Array(n * HOP); waves.forEach((w, k) => y.set(w, at[k] * HOP));
  return { y, at: [...at, n] };
}

/** 客戶端的發聲時序：封包等下一個畫面幀，再對齊 20 ms 的混音網格。回傳每個 tick 的樣本位置（平均為 0，4 的倍數） */
function timing(T, rnd = Math.random) {
  const shift = rnd() * .02, p = Float64Array.from({ length: T }, (_, t) => Math.ceil((t * .05 + rnd() / 60 + shift) / .02 - 1e-9) * .02 - t * .05), m = p.reduce((a, b) => a + b, 0) / T;
  return p.map((v, t) => Math.round((v - m + t * .05) * FS / 4) * 4);
}
const rng = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 2 ** 32; };

/** 起始解：mel 能量的卷積式 NMF。渲染／伴隨核心和波形共用，只是「一個 tick 的樣本」換成「一幀的 mel 帶」 */
async function nmf(gpu, bank, mix, T, iters = 40, M = 128, l1 = .3) {
  const K = bank.length, sp = new Spectral(gpu, 2048, HOP, melBank(M, 40, 11500)), shift = y => { const o = new Float32Array(y.length + 176); o.set(y, 176); return o; };
  const c = chain(bank.map(b => b.wave)), W = (await sp.analyse(shift(c.y))).E, V = (await sp.analyse(shift(mix))).E;
  const syn = new Synth(gpu, bank.map((_, k) => W.subarray(c.at[k] * M, Math.min(c.at[k + 1], c.at[k] + 30) * M)), T, M, 0, 30 * M);
  syn.place(Uint32Array.from({ length: T }, (_, t) => t * M));
  const back = async r => { gpu.write(syn.gx, r); gpu.run([syn.adjointJob]); return gpu.read(syn.G); };
  const R = new Float32Array(syn.gx.size / 4), H = new Float32Array(T * K).fill(1e-2), n = T * M;
  R.fill(1, 0, n); const D = await back(R); let mean = 0; for (const v of D) mean += v / D.length;
  for (let it = 0; it < iters; it++) {
    syn.load(H); gpu.run([syn.renderJob]); const L = await gpu.read(syn.x);
    for (let i = 0; i < n; i++) R[i] = V[i] / (L[i] + 1e-9);
    const N = await back(R); let top = 0;
    for (let i = 0; i < H.length; i++) { H[i] *= N[i] / (D[i] + l1 * mean); if (H[i] > top) top = H[i]; }
    for (let i = 0; i < H.length; i++) if (H[i] < 1e-7 * top) H[i] = 0;
  }
  syn.free();
  return H.map(Math.sqrt);
}

/** 起音價格：原曲有起音的 tick 便宜、沒有的貴 → 起音對齊節奏，不會每 tick 都重彈 */
async function onsetPrice(gpu, mix, T, lo = .6, hi = 1.7) {
  const sp = new Spectral(gpu, 1024, 240, melBank(128, 0, 12000)), { E, F, B } = { ...await sp.analyse(mix), B: 128 }, flux = new Float32Array(F);
  let top = 0; for (const v of E) if (v > top) top = v;
  const dB = E.map(v => Math.max(10 * Math.log10(Math.max(v, 1e-10)), 10 * Math.log10(top) - 80));
  for (let f = 1; f < F; f++) { let s = 0; for (let b = 0; b < B; b++) s += Math.max(dB[f * B + b] - dB[(f - 1) * B + b], 0); if (f + 2 < F) flux[f + 2] = s / B; }      // +2：補回分析窗提早看到起音的 20 ms
  const v = Float32Array.from({ length: T }, (_, t) => { let m = 0; for (let f = Math.max(5 * t - 1, 0); f < 5 * t + 5 && f < F; f++) m = Math.max(m, flux[f]); return m; });
  const p = v.slice().sort()[Math.floor(.85 * (T - 1))] + 1e-9;
  return v.map(x => hi - (hi - lo) * Math.min(x / p, 1));
}

/** 每顆音的「重要性」：單獨響的時候有多大聲、多久（響度對時間加總），平均為 1 */
async function loudnessOf(gpu, bank) {
  const sp = new Spectral(gpu, 2048, 600, roex(.5, 40, 11000)), c = chain(bank.map(b => b.wave)), N = sp.loudness((await sp.analyse(c.y.map(v => 3 * v))).E);
  const v = bank.map((_, k) => { let s = 0; for (let i = c.at[k] * 2 * sp.B; i < (c.at[k + 1] * 2 - 1) * sp.B; i++) s += N[i]; return s; }), m = v.reduce((a, b) => a + b) / v.length;
  return Float32Array.from(v, x => x / m);
}

/** 挑音與放置（CPU）。a：[T × K] 想要的增益；回傳 n：顆數、R：放好之後的真實增益 */
class Board {
  constructor(hall, bank, value, floor) {
    const T = hall.T, K = bank.length;
    Object.assign(this, { hall, T, K, value, floor, occ: Int32Array.from(bank, b => b.ticks + 1), sand: Uint8Array.from(bank, b => b.instrument === 'snare') });
    this.J = Math.max(...hall.slots.map(s => s.length)); this.last = Math.max(...this.occ);
    this.lg = new Float32Array(T * this.J).fill(-99); this.g = new Float32Array(T * this.J); this.kind = new Uint8Array(T * this.J).fill(2);
    hall.slots.forEach((s, t) => s.forEach((q, j) => { const i = t * this.J + j; this.kind[i] = q.kind; if (q.kind < 2) { this.g[i] = q.g; this.lg[i] = Math.log(q.g); } }));
    this.cap = Int32Array.from(hall.slots, s => Math.min(s.filter(q => q.kind < 2 && q.g > .05).length, PER_TICK));
    this.gmax = Float32Array.from(hall.slots, s => s.filter(q => q.kind < 2)[9].g);          // 第 10 大：大聲的音通常不只一顆
    this.weight = Float32Array.from(value, (v, k) => v / (this.occ[k] / VOICES + 1 / PER_TICK));
    this.n = new Uint8Array(T * K); this.R = new Float32Array(T * K); this.P = new Int16Array(T * this.J);
  }
  /** 依「重要性 × 響度 ÷ 佔用的資源」由高到低挑，直到聲道或格子用完 */
  pick(a) {
    const { T, K, occ, cap, gmax, sand, n, weight } = this, key = []; n.fill(0);
    for (let t = 0, i = 0; t < T; t++) for (let k = 0; k < K; k++, i++) if (a[i] > this.floor[t]) key.push(Math.round(-1e6 * Math.log(weight[k] * a[i] ** .6)) * 2 ** 24 + i);
    const order = Float64Array.from(key).sort(), V = new Int32Array(T + this.last + 1), U = new Int32Array(T), S = new Int32Array(T);
    for (const q of order) {
      const i = q - Math.floor(q / 2 ** 24) * 2 ** 24, t = i / K | 0, k = i - t * K, end = t + occ[k];
      next: for (let c = Math.max(Math.round(a[i] / Math.max(gmax[t], .3)), 1); c > 0; c--) {
        if (U[t] >= cap[t] || sand[k] && S[t] >= 10) break;
        for (let u = t; u < end; u++) if (V[u] >= VOICES) break next;
        for (let u = t; u < end; u++) V[u]++;
        U[t]++; S[t] += sand[k]; n[i]++;
      }
    }
    this.voices = V; return n;
  }
  /** 每個 tick 由大聲到小聲，逐顆挑增益最接近「還缺多少 ÷ 還剩幾顆」的空格 */
  place(a) {
    const { T, K, J, n, R, P, g, lg, kind, sand } = this; R.fill(0); P.fill(-1);
    for (let t = 0; t < T; t++) {
      const ks = []; for (let k = 0, i = t * K; k < K; k++, i++) if (n[i]) ks.push(k);
      ks.sort((p, q) => sand[q] - sand[p] || a[t * K + q] / n[t * K + q] - a[t * K + p] / n[t * K + p]);
      for (const k of ks) for (let c = n[t * K + k], i = t * K + k; c > 0; c--) {
        const want = Math.log(Math.max((a[i] - R[i]) / c, 1e-3)); let best = -1, e = 1e9;
        for (let j = t * J; j < t * J + J; j++) {
          if (P[j] >= 0 || (sand[k] ? kind[j] !== 1 : kind[j] === 2)) continue;
          const d = Math.abs(lg[j] - want); if (d < e) { e = d; best = j; } if (lg[j] < want) break;
        }
        if (best < 0) break;
        P[best] = k; R[i] += g[best];
      }
    }
    return R;
  }
}

/** 每個 tick 附近 16 秒裡，大聲的音大約多大（0.25–1）：步長、最小音量都跟著它，安靜段才不會被當成雜訊 */
function sizeOf(A, T, K) {
  const step = 80, L = Math.min(320, T), v = [];
  for (let t = 0; t <= T; t += step) {
    const a = Math.min(Math.max(t - 160, 0), T - L), w = A.subarray(a * K, (a + L) * K); let top = 0; for (const x of w) if (x > top) top = x;
    const s = w.filter(x => x > .02 * top).sort(); v.push(Math.min(Math.max((s[Math.floor(.97 * (s.length - 1))] ?? 0) / 1.2, .25), 1));
  }
  v.push(v.at(-1));
  return Float32Array.from({ length: T }, (_, t) => { const i = Math.floor(t / step), f = t / step - i; return v[i] * (1 - f) + v[i + 1] * f; });
}

/**
 * bank：[{ instrument, note, wave, ticks }]，依波形長度由長到短；song：{ voc, bg, line }（24 kHz 目標與每 10 ms 的旋律線）
 * 三段：放鬆（連續音量 + 價格）→ 收斂（逐漸換成放進格子後的真實音量）→ 微調（選音固定，只換格子）
 */
async function solve(gpu, bank, hall, song, opt = {}) {
  const o = { relax: 40, ramp: 60, polish: 20, lr: .1, rel: 2, seed: 1, onStep() {}, ...opt }, T = hall.T, K = bank.length, n = T * K, rnd = rng(o.seed), total = o.relax + o.ramp + o.polish;
  const mix = song.voc.map((v, i) => v + song.bg[i]); let e = 0; for (const v of mix) e += v * v / mix.length;
  const s = 1 / Math.sqrt(e), tail = 28800, fit = y => { const z = new Float32Array(T * HOP + tail); z.set(y.subarray(0, z.length)); return z.map(v => v * s); };
  const A = await nmf(gpu, bank, mix, T); for (let i = 0; i < n; i++) A[i] /= Math.exp(GAIN);
  const price = await onsetPrice(gpu, mix, T), size = sizeOf(A, T, K), board = new Board(hall, bank, await loudnessOf(gpu, bank), size.map(v => .05 * v)), { occ, gmax, cap } = board;
  const syn = new Synth(gpu, bank.map(b => b.wave), T, HOP, 4096, tail + 4096), J = await Objective.create(syn, fit(song.voc), fit(mix), song.line, Math.exp(GAIN) * s, o.objective);
  const m = new Float32Array(n), v = new Float32Array(n), X = new Float32Array(n), len = T + board.last + 1, D = new Float64Array(len), cum = new Float64Array(len + 1), us = new Float64Array(T), lv = new Float64Array(len), ls = new Float64Array(T);
  const occMean = occ.reduce((a, b) => a + b) / K;
  let unit = 0, soft = 0;
  for (let it = 1; it <= total; it++) {
    const fixed = it > o.relax + o.ramp, ph = Math.min(Math.max((it - o.relax) / o.ramp, 0), 1), al = fixed ? 1 : Math.min(.7, 1.4 * ph), c = fixed ? it - o.relax - o.ramp : it;
    if (al > 0 && !(fixed && c > 1)) board.pick(A);
    if (fixed && c === 1) { for (let i = 0; i < n; i++) if (!board.n[i]) A[i] = 0; m.fill(0); v.fill(0); }
    if (ph > .25) board.place(A);
    if (al > 0) { const R = ph > .25 ? board.R : null; for (let i = 0; i < n; i++) X[i] = al * (R ? R[i] : board.n[i] ? A[i] : 0) + (1 - al) * A[i]; }
    syn.place(timing(T, rnd)); syn.load(al > 0 ? X : A);
    gpu.run([syn.renderJob, ...J.jobs, syn.adjointJob], [syn.gx, ...J.clear]);
    const G = await gpu.read(syn.G), b1 = 1 / (1 - .9 ** c), b2 = 1 / (1 - .99 ** c), decay = fixed ? .12 * (1 - .8 * c / o.polish) : .15 ** ph;
    // 價格：某個 tick 的聲道或格子超額才漲價，占用那段時間的音都要付；沒滿之前多放一顆不用錢
    if (!fixed) {
      D.fill(0); us.fill(0); let a1 = 0, cnt = 0;
      for (let t = 0, i = 0; t < T; t++) { const q = .1 * size[t], gm = gmax[t]; for (let k = 0; k < K; k++, i++) { const a = A[i]; if (a > .1 * q) { const u = a / (a + q) + (a > gm ? a / gm - 1 : 0); us[t] += u; D[t] += u; D[t + occ[k]] -= u; if (a > .2 * q) { a1 += Math.abs(G[i]); cnt++; } } } }
      unit = a1 / Math.max(cnt, 1);
      for (let t = 0, uv = 0; t < T; t++) {
        uv += D[t]; const step = .25 * size[t] * unit, over = (x, lim) => Math.min(Math.max(x / lim - 1, -.3), 1);
        lv[t] = Math.max(lv[t] + step / occMean * over(uv, VOICES), 0); ls[t] = Math.max(ls[t] + step * over(us[t], cap[t]), 0);
      }
      for (let t = 0; t < len; t++) cum[t + 1] = cum[t] + lv[t];
    }
    // Adam；步長隨音量等比例放大，因為耳朵在意的是相對變化
    let vm = 0, cnt = 0;
    for (let t = 0, i = 0; t < T; t++) {
      const q = .1 * size[t], gm = gmax[t], base = ls[t] - cum[t], pr = price[t], lr = o.lr * decay * b1, sz = size[t] / o.rel;
      for (let k = 0; k < K; k++, i++) {
        const a = A[i], nn = board.n[i]; if (fixed && !nn) continue;
        const r = q / (a + q), g = fixed ? G[i] : G[i] + (cum[t + occ[k]] + base) * pr * (.35 * r * r / q + (a > gm ? 1 / gm : 0));
        const mi = m[i] = .9 * m[i] + .1 * g, vi = v[i] = .99 * v[i] + .01 * g * g; vm += vi; cnt++;
        if (a === 0 && mi >= 0) continue;
        const x = a - lr * o.rel * (sz + a) * mi / (Math.sqrt(vi * b2) + soft + 1e-20), lo = fixed ? .02 * size[t] : 0, hi = fixed ? nn * gm * 1.3 : 4 * gm;
        A[i] = x < lo ? lo : x > hi ? hi : x;
      }
    }
    soft = .3 * Math.sqrt(vm / cnt);
    await o.onStep(it, total, J);
  }
  board.place(A); syn.free();
  return board;
}
Object.assign(globalThis, { solve, nmf, loudnessOf, onsetPrice, Board, timing, rng, chain, melBank, VOICES, GAIN });
