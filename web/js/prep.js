'use strict';
// 前處理（CPU）：音檔 → 人聲／伴奏 → 旋律線 → 求解目標。演算法與 noteblock/melody_first.py、cart_song.py 相同。
const FS = 24000, HOP = 1200, SR = 44100, H10 = 240, LOUD = 10 ** (-24 / 20);          // 求解取樣率、1 tick、音檔取樣率、10 ms
/** 長迴圈中途讓出主執行緒，畫面才會動 */
const breathe = (last => async () => { if (performance.now() - last > 40) { await new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); r(); }; c.port2.postMessage(0); }); last = performance.now(); } })(0);
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
const percentile = (v, p) => { const s = Float64Array.from(v).sort(), i = p / 100 * (s.length - 1), a = Math.floor(i); return s[a] + (s[Math.min(a + 1, s.length - 1)] - s[a]) * (i - a); };
const hanning = n => Float64Array.from({ length: n }, (_, i) => n === 1 ? 1 : .5 - .5 * Math.cos(2 * Math.PI * i / (n - 1)));

/** 任意 2·3·5 合成長度的複數 FFT（Stockham）。run(re, im) 原地；反轉換用 run(im, re) 再除以 n */
class FFTc {
  constructor(n) {
    this.n = n; this.f = []; let m = n; for (const p of [4, 2, 3, 5]) while (m % p === 0) { this.f.push(p); m /= p; }
    if (m !== 1) throw new Error('FFT 長度 ' + n);
    this.c = Float64Array.from({ length: n }, (_, i) => Math.cos(2 * Math.PI * i / n)); this.s = Float64Array.from({ length: n }, (_, i) => -Math.sin(2 * Math.PI * i / n));
    this.a = new Float64Array(n); this.b = new Float64Array(n);
  }
  run(re, im) {
    const { n, c, s } = this; let xr = re, xi = im, yr = this.a, yi = this.b, l = 1;
    for (const p of this.f) {
      const m = n / p, q = n / (l * p);                         // l：已完成的長度
      for (let k = 0; k < l; k++) for (let j = 0; j < q; j++) {
        const i = k * q + j, o = (k * q * p) + j;               // 輸入 o + r·q，輸出 i + r·m
        if (p === 4) {
          const w1 = k * q, w2 = 2 * w1, w3 = 3 * w1, r0 = xr[o], i0 = xi[o], a1 = xr[o + q], b1 = xi[o + q], a2 = xr[o + 2 * q], b2 = xi[o + 2 * q], a3 = xr[o + 3 * q], b3 = xi[o + 3 * q];
          const r1 = a1 * c[w1] - b1 * s[w1], i1 = a1 * s[w1] + b1 * c[w1], r2 = a2 * c[w2] - b2 * s[w2], i2 = a2 * s[w2] + b2 * c[w2], r3 = a3 * c[w3] - b3 * s[w3], i3 = a3 * s[w3] + b3 * c[w3];
          const pr = r0 + r2, pi = i0 + i2, qr = r0 - r2, qi = i0 - i2, ur = r1 + r3, ui = i1 + i3, vr = r1 - r3, vi = i1 - i3;
          yr[i] = pr + ur; yi[i] = pi + ui; yr[i + m] = qr + vi; yi[i + m] = qi - vr; yr[i + 2 * m] = pr - ur; yi[i + 2 * m] = pi - ui; yr[i + 3 * m] = qr - vi; yi[i + 3 * m] = qi + vr;
        } else for (let u = 0; u < p; u++) {
          let r = 0, t = 0; for (let v = 0; v < p; v++) { const w = v * (k + u * l) * q % n, a = xr[o + v * q], b = xi[o + v * q]; r += a * c[w] - b * s[w]; t += a * s[w] + b * c[w]; }
          yr[i + u * m] = r; yi[i + u * m] = t;
        }
      }
      [xr, yr] = [yr, xr]; [xi, yi] = [yi, xi]; l *= p;
    }
    if (xr !== re) { re.set(xr); im.set(xi); }
  }
}

/** 帶限重取樣（Kaiser 窗 sinc，多相） */
function resample(y, from, to) {
  if (from === to) return Float32Array.from(y);
  const g = (a, b) => b ? g(b, a % b) : a, d = g(from, to), up = to / d, dn = from / d, fc = Math.min(1, to / from) * .97, half = Math.ceil(24 / fc), N = Math.ceil(y.length * up / dn), out = new Float32Array(N);
  const I0 = x => { let s = 1, t = 1; for (let k = 1; k < 30; k++) { t *= (x / 2 / k) ** 2; s += t; } return s; }, L = 2 * half, h = new Float32Array(up * L);
  for (let p = 0; p < up; p++) for (let i = 0; i < L; i++) { const x = i - half + 1 - p / up, u = x / half, a = Math.PI * fc * x; h[p * L + i] = Math.abs(u) < 1 ? fc * (a ? Math.sin(a) / a : 1) * I0(9 * Math.sqrt(1 - u * u)) / I0(9) : 0; }
  for (let n = 0, p = 0, b = 0; n < N; n++) {
    let s = 0; const o = b - half + 1, lo = Math.max(0, -o), hi = Math.min(L, y.length - o), q = p * L;
    for (let i = lo; i < hi; i++) s += y[o + i] * h[q + i];
    out[n] = s; p += dn; while (p >= up) { p -= up; b++; }
  }
  return out;
}

// ---------------------------------------------------------------- 人聲分離：UVR MDX-Net（Kim_Vocal_2），ONNX Runtime 的 WebGPU 後端

/** ch：[左, 右]（44.1 kHz）→ 人聲（單聲道）。每次處理 5.75 秒，前後多算 3840 點再丟掉 */
async function separate(session, ch, onStep = () => {}) {
  const N = 7680, HP = 1024, F = 3072, T = 256, trim = N / 2, size = HP * (T - 1), gen = size - 2 * trim, n = ch[0].length, out = new Float32Array(n), fft = new FFTc(N), H = N / 2;
  const win = Float64Array.from({ length: N }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / N)), re = new Float64Array(N), im = new Float64Array(N), X = new Float32Array(4 * F * T), y = new Float64Array(size + N), w = new Float64Array(size + N);
  for (let t = 0; t < T; t++) for (let i = 0; i < N; i++) w[t * HP + i] += win[i] ** 2;
  for (let at = 0; at < n; at += gen) {
    const get = (c, i) => { i = i < 0 ? -i : i >= size ? 2 * size - 2 - i : i; const j = at - trim + i; return j >= 0 && j < n ? c[j] : 0; };      // 段落邊緣鏡射，同 torch.stft
    for (let t = 0; t < T; t++) {                               // 左右聲道當成複數的實部、虛部，一次轉換
      for (let i = 0; i < N; i++) { const j = t * HP - H + i; re[i] = get(ch[0], j) * win[i]; im[i] = get(ch[1], j) * win[i]; }
      fft.run(re, im);
      for (let k = 3; k < F; k++) {
        const a = re[k], b = im[k], c = re[N - k], d = im[N - k], i = k * T + t, q = F * T;
        X[i] = (a + c) / 2; X[q + i] = (b - d) / 2; X[2 * q + i] = (b + d) / 2; X[3 * q + i] = (c - a) / 2;
      }
      await breathe();
    }
    const r = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', X, [1, 4, F, T]) }), Y = r[session.outputNames[0]].data; y.fill(0);
    for (let t = 0; t < T; t++) {                               // 只要單聲道，所以直接反轉換 (左 + 右) / 2
      re.fill(0); im.fill(0);
      for (let k = 0; k < F; k++) { const i = k * T + t, q = F * T, a = (Y[i] + Y[2 * q + i]) / 2, b = (Y[q + i] + Y[3 * q + i]) / 2; re[k] = a; im[k] = b; if (k) { re[N - k] = a; im[N - k] = -b; } }
      fft.run(im, re); for (let i = 0; i < N; i++) y[t * HP + i] += re[i] / N * win[i];
      await breathe();
    }
    for (let i = 0; i < gen && at + i < n; i++) out[at + i] = 1.009 * y[H + trim + i] / w[H + trim + i];      // 1.009：這個模型的音量補償
    onStep(Math.min((at + gen) / n, 1));
  }
  return out;
}

// ---------------------------------------------------------------- 旋律線

/** pYIN（同 librosa.pyin：fmin 120、fmax 1100、窗 2048、每 10 ms）→ 每幀的 MIDI 音高或 NaN */
async function pyin(y) {
  const W = 2048, lo = 21, hi = 200, fmin = 120, B = 384, n = y.length, F = Math.floor(n / H10) + 1, x = new Float64Array(n + W); x.set(y, W / 2);
  const L = hi - lo + 1, D = new Float32Array(F * (hi + 1)), P = new Float64Array(n + W + 1), S = new Float64Array(n + W + 1), a0 = new Float64Array(F);
  for (let i = 0; i < n + W; i++) S[i + 1] = S[i] + x[i] * x[i];
  for (let f = 0; f < F; f++) a0[f] = S[f * H10 + W] - S[f * H10];
  for (let k = 1; k <= hi; k++) {                               // 差值函數：每個延遲沿整首歌做一次前綴和
    for (let i = 0; i < n + W - k; i++) P[i + 1] = P[i] + x[i] * x[i + k];
    for (let f = 0; f < F; f++) { const s = f * H10; D[f * (hi + 1) + k] = 2 * (a0[f] - (P[s + W - k] - P[s])) - (S[s + k] - S[s]); }
    await breathe();
  }
  const cdf = v => 1 - (1 - v) ** 19 - 19 * v * (1 - v) ** 18, beta = Float64Array.from({ length: 100 }, (_, i) => cdf((i + 1) / 100) - cdf(i / 100)), tiny = 1e-300, TW = 35;
  const lt = [], norm = new Float64Array(B); for (let d = 0; d <= TW; d++) lt.push(Math.log(1 - d / 36));
  for (let i = 0; i < B; i++) { let s = 0; for (let j = Math.max(i - TW, 0); j <= Math.min(i + TW, B - 1); j++) s += 1 - Math.abs(i - j) / 36; norm[i] = Math.log(s); }
  const stay = Math.log(.98), sw = Math.log(.02), back = new Uint16Array(F * 2 * B), obs = new Float64Array(B), d = new Float64Array(L); let v = new Float64Array(2 * B), nv = new Float64Array(2 * B);
  const best = [new Float64Array(B), new Float64Array(B)], arg = [new Uint16Array(B), new Uint16Array(B)];
  for (let f = 0; f < F; f++) {
    let c = 0; for (let k = 1; k <= hi; k++) { const q = D[f * (hi + 1) + k]; c += q; if (k >= lo) d[k - lo] = q / (c / k + 1e-38); }
    const tr = []; for (let i = 0; i < L; i++) if (i === 0 ? d[0] < d[1] : d[i] < d[i - 1] && (i === L - 1 || d[i] <= d[i + 1])) tr.push(i);
    obs.fill(0); let sum = 0;
    if (tr.length) {
      const p = new Float64Array(tr.length); let g = 0; tr.forEach((i, j) => { if (d[i] < d[tr[g]]) g = j; });
      for (let h = 0; h < 100; h++) {
        const th = (h + 1) / 100; let N = 0; for (const i of tr) if (d[i] < th) N++;
        if (!N) { p[g] += .01 * beta[h]; continue; }
        const z = (1 - Math.exp(-2)) / (1 - Math.exp(-2 * N)); let r = 0; tr.forEach((i, j) => { if (d[i] < th) p[j] += z * Math.exp(-2 * r++) * beta[h]; });
      }
      tr.forEach((i, j) => { let s = 0; if (i > 0 && i < L - 1) { const a = d[i + 1] + d[i - 1] - 2 * d[i], b = (d[i + 1] - d[i - 1]) / 2; if (Math.abs(b) < Math.abs(a)) s = -b / a; } if (p[j]) obs[clamp(Math.round(120 * Math.log2(FS / (lo + i + s) / fmin)), 0, B - 1)] = p[j]; });
      for (const q of obs) sum += q; sum = Math.min(sum, 1);
    }
    const un = Math.log((1 - sum) / B + tiny);
    if (!f) for (let j = 0; j < B; j++) { v[j] = Math.log(obs[j] + tiny); v[B + j] = un; }
    else {
      for (let g = 0; g < 2; g++) for (let j = 0; j < B; j++) { let b = -Infinity, a = j; for (let i = Math.max(j - TW, 0), e = Math.min(j + TW, B - 1); i <= e; i++) { const q = v[g * B + i] - norm[i] + lt[i < j ? j - i : i - j]; if (q > b) { b = q; a = i; } } best[g][j] = b; arg[g][j] = a; }
      for (let g = 0; g < 2; g++) for (let j = 0; j < B; j++) { const a = best[0][j] + (g ? sw : stay), b = best[1][j] + (g ? stay : sw); nv[g * B + j] = Math.max(a, b) + (g ? un : Math.log(obs[j] + tiny)); back[f * 2 * B + g * B + j] = a >= b ? arg[0][j] : B + arg[1][j]; }
      [v, nv] = [nv, v];
    }
    await breathe();
  }
  const m = new Float64Array(F).fill(NaN); let s = 0; for (let i = 1; i < 2 * B; i++) if (v[i] > v[s]) s = i;
  for (let f = F - 1; f >= 0; f--) { if (s < B) m[f] = 69 + 12 * Math.log2(fmin * 2 ** (s / 120) / 440); s = back[f * 2 * B + s]; }
  return m;
}

/** 人聲 → { m：原始音高, line：半音旋律線（NaN = 沒唱）, tune：整體調音偏差 }，每 10 ms 一格 */
async function track(voc) {
  const m = await pyin(voc), F = m.length, S = new Float64Array(voc.length + 1); for (let i = 0; i < voc.length; i++) S[i + 1] = S[i] + voc[i] ** 2;
  const rms = Float64Array.from(m, (_, f) => Math.sqrt((S[Math.min(f * H10 + 512, voc.length)] - S[Math.max(f * H10 - 512, 0)]) / 1024)), gate = .15 * percentile(rms, 95);
  let cr = 0, ci = 0; for (let f = 0; f < F; f++) { if (rms[f] < gate) m[f] = NaN; if (m[f] === m[f]) { cr += rms[f] * Math.cos(2 * Math.PI * m[f]); ci += rms[f] * Math.sin(2 * Math.PI * m[f]); } }
  const tune = Math.atan2(ci, cr) / (2 * Math.PI), LOW = 45, K = 45, hist = new Float64Array(12), scale = [0, 2, 4, 5, 7, 9, 11];
  for (let f = 0; f < F; f++) if (m[f] === m[f]) hist[(Math.round(m[f] - tune) % 12 + 12) % 12] += rms[f];
  const fits = hist.map((_, r) => scale.reduce((s, d) => s + hist[(r + d) % 12], 0)), key = fits.indexOf(Math.max(...fits));
  // 維特比：換一個半音要付 5 的代價，抖音與滑音不會讓旋律線跳動；調外的半音稍貴
  const back = new Uint8Array(F * K); let D = new Float64Array(K);
  for (let f = 0; f < F; f++) {
    const ok = m[f] === m[f]; let j = 0; for (let k = 1; k < K; k++) if (D[k] < D[j]) j = k;
    const jump = D[j] + 5 * (ok ? 1 : .2);
    for (let k = 0; k < K; k++) { const c = ok ? Math.max(Math.min(Math.abs(m[f] - tune - LOW - k), 2) - .25, 0) + (scale.includes(((LOW + k - key) % 12 + 12) % 12) ? 0 : .45) : 0; if (f) { back[f * K + k] = D[k] <= jump ? k : j; D[k] = Math.min(D[k], jump) + c; } else D[k] = c; }
  }
  const line = new Float32Array(F); let s = D.indexOf(Math.min(...D)); for (let f = F - 1; f >= 0; f--) { line[f] = m[f] === m[f] ? LOW + s : NaN; s = back[f * K + s]; }
  // 補上 < 60 ms 的空洞（子音）；太短的音併進音高最近的相鄰音，孤立的碎片去掉
  for (let a = 0; a < F;) { let b = a + 1; const gap = line[a] !== line[a]; while (b < F && (gap ? line[b] !== line[b] : line[b] === line[a])) b++; if (gap && a > 0 && b < F && b - a <= 6) line.fill(line[a - 1], a, b); a = b; }
  for (;;) {
    let r = null; for (const q of runs(line, 1)) if (q[1] - q[0] < 7 && (!r || q[1] - q[0] < r[1] - r[0])) r = q;
    if (!r) break;
    const near = [r[0] - 1, r[1]].filter(q => q >= 0 && q < F && line[q] === line[q]).map(q => line[q]).sort((p, q) => Math.abs(p - r[2]) - Math.abs(q - r[2]));
    line.fill(near.length ? near[0] : NaN, r[0], r[1]);
  }
  return { m, line, tune };
}

/** 人聲的諧波搬到半音旋律線上（各諧波振幅沿用原聲，母音不變）；無聲段與 5 kHz 以上的氣音保留原樣 */
async function toGrid(voc, { m, line }) {
  const N = 1024, n = voc.length, F = m.length, HN = 48, A = new Float32Array(F * HN), w = hanning(N), sum = w.reduce((a, b) => a + b), on = new Uint8Array(F), g = new Float64Array(F), hz = q => 440 * 2 ** ((q - 69) / 12);
  let last = 440;
  for (let f = 0; f < F; f++) {
    const q = m[f] === m[f] ? m[f] : line[f]; on[f] = line[f] === line[f] ? 1 : 0; g[f] = last = on[f] ? hz(line[f]) : last;
    if (!on[f]) continue;
    const om = 2 * Math.PI * hz(q) / FS, top = Math.min(HN, Math.ceil(.45 * FS / hz(q)) - 1), base = f * H10 - N / 2;
    for (let h = 1; h <= top; h++) { const c = Math.cos(om * h), s = Math.sin(om * h); let pr = Math.cos(om * h * N / 2), pi = -Math.sin(om * h * N / 2), a = 0, b = 0; for (let i = 0; i < N; i++) { const j = base + i, v = j >= 0 && j < n ? voc[j] * w[i] : 0; a += v * pr; b += v * pi; const t = pr * c - pi * s; pi = pr * s + pi * c; pr = t; } A[f * HN + h - 1] = 2 * Math.hypot(a, b) / sum; }
    await breathe();
  }
  const hp = highpass(voc), out = new Float32Array(n), soft = Float64Array.from(on, (_, f) => ((on[f - 1] ?? 0) + on[f] + (on[f + 1] ?? 0)) / 3); let ph = 0;
  for (let i = 0; i < n; i++) {
    const f = Math.min(Math.floor(i / H10), F - 1), e = Math.min(f + 1, F - 1), u = i / H10 - f, hzz = g[f] + (g[e] - g[f]) * u, gate = soft[f] + (soft[e] - soft[f]) * u; ph = (ph + 2 * Math.PI * hzz / FS) % (2 * Math.PI);
    let y = 0;
    if (on[f] || on[e]) { const c = 2 * Math.cos(ph); let a = 1, b = c / 2; for (let h = 0, top = Math.min(HN, .47 * FS / hzz); h < HN && h + 1 < top; h++) { const p = A[f * HN + h]; y += (p + (A[e * HN + h] - p) * u) * b; const t = c * b - a; a = b; b = t; } }
    out[i] = y + voc[i] * (1 - gate) + .7 * hp[i] * gate; if (!(i & 65535)) await breathe();
  }
  return out;
}
/** 5 kHz 四階 Butterworth 高通，正反各濾一次（零相位） */
function highpass(x) {
  const y = Float64Array.from(x), w = 2 * Math.PI * 5000 / FS, c = Math.cos(w);
  for (let pass = 0; pass < 2; pass++) { for (const Q of [.541196, 1.306563]) { const al = Math.sin(w) / (2 * Q), a0 = 1 + al, b0 = (1 + c) / 2 / a0, a1 = -2 * c / a0, a2 = (1 - al) / a0; let p = 0, q = 0; for (let i = 0; i < y.length; i++) { const v = y[i], o = b0 * v + p; p = -2 * b0 * v - a1 * o + q; q = b0 * v - a2 * o; y[i] = o; } } y.reverse(); }
  return y;
}

/** 伴奏讓位：唱歌時中頻退 14 dB、低音退 6 dB、鈸類退 10 dB；沒唱時退 6 dB */
async function duck(bg, line) {
  const N = 2048, h = 512, n = bg.length, k = hanning(41), F = line.length, sing = Float64Array.from({ length: F }, (_, f) => { let s = 0; for (let j = -20; j <= 20; j++) if (line[f + j] === line[f + j] && f + j >= 0 && f + j < F) s += k[j + 20]; return Math.min(s / 12, 1); });
  const pts = [20, 140, 260, 3500, 6500, 12000].map(Math.log2), val = [-6, -6, -14, -14, -10, -10], S = Float64Array.from({ length: N / 2 + 1 }, (_, b) => { const o = Math.log2(Math.max(b * FS / N, 1)); let i = 0; while (i < 5 && o > pts[i + 1]) i++; return i > 4 ? -10 : val[i] + (val[i + 1] - val[i]) * clamp((o - pts[i]) / (pts[i + 1] - pts[i]), 0, 1); });
  const win = Float64Array.from({ length: N }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / N)), fft = new FFTc(N), re = new Float64Array(N), im = new Float64Array(N), out = new Float32Array(n);
  for (let s = -N / 2; s < n; s += h) {
    const f = clamp(Math.round((s + N / 2) / H10), 0, F - 1), a = sing[f];
    for (let i = 0; i < N; i++) { re[i] = (bg[s + i] ?? 0) * win[i]; im[i] = 0; }
    fft.run(re, im); for (let b = 0; b <= N / 2; b++) { const q = 10 ** ((-6 * (1 - a) + S[b] * a) / 20); re[b] *= q; im[b] *= q; if (b && b < N / 2) { re[N - b] *= q; im[N - b] *= q; } }
    fft.run(im, re); for (let i = Math.max(0, -s); i < N && s + i < n; i++) out[s + i] += re[i] / N * win[i] / 1.5;      // hann² 以 1/4 重疊的總和 = 1.5
    await breathe();
  }
  return out;
}

/** 慢速音量曲線：把每 3.5 秒的響度和最大聲段落的距離減半（最多放大 11 dB） */
function slowGain(mix) {
  const n = Math.ceil(mix.length / 1200), p = new Float64Array(n); for (let i = 0; i < mix.length; i++) p[i / 1200 | 0] += mix[i] ** 2 / 1200;
  const conv = (v, k, edge) => { const s = k.reduce((a, b) => a + b), r = k.length >> 1; return Float64Array.from(v, (_, i) => { let o = 0; for (let j = 0; j < k.length; j++) { const q = i + j - r; o += k[j] * (q >= 0 && q < v.length ? v[q] : edge ? v[clamp(q, 0, v.length - 1)] : 0); } return o / s; }); };
  const L = conv(p, hanning(Math.max(3, Math.min(71, (n >> 1) * 2 + 1)))).map(v => 10 * Math.log10(v + 1e-9)), top = percentile(L, 97), g = conv(L.map(v => Math.min(Math.max(top - v, 0) * .5, 11)), hanning(41), true);
  return Float32Array.from(mix, (_, i) => { const u = clamp((i - 600) / 1200, 0, n - 1), a = Math.floor(u); return 10 ** ((g[a] + (g[Math.min(a + 1, n - 1)] - g[a]) * (u - a)) / 20); });
}

/** 人聲、伴奏（24 kHz 單聲道）→ 求解目標 { voc, bg, line } */
async function prepare(v, b) {
  const n = Math.min(v.length, b.length), mix = new Float32Array(n); let e = 0; for (let i = 0; i < n; i++) e += Math.abs(mix[i] = v[i] + b[i]);
  if (n < FS / 2 || !(e / n > 1e-6)) throw new Error('音檔太短或沒有聲音');
  const q = slowGain(mix), va = q.map((g, i) => g * v[i]), ba = q.map((g, i) => g * b[i]), t = await track(va);
  // 求解器用絕對音量決定放幾顆音符，所以先把每首歌調到同樣大聲：太小聲會空著聲道不用，太大聲會把聲道花在疊音量
  const voc = await toGrid(va, t), bg = await duck(ba, t.line); let p = 0; for (let i = 0; i < n; i++) p += (voc[i] + bg[i]) ** 2 / n;
  const g = LOUD / Math.sqrt(p); return { voc: voc.map(x => x * g), bg: bg.map(x => x * g), line: t.line, tune: t.tune, m: t.m };
}
Object.assign(globalThis, { FS, HOP, SR, FFTc, resample, separate, prepare, clamp, percentile, breathe });
