'use strict';
// 聽覺目標函數。每一項都是「短時傅立葉 → 聽覺濾波器 → 響度」，在一個著色器裡算完誤差並把梯度寫回波形。
const LEVEL = 10 ** 7;                                   // 目標整首 RMS = 70 dB SPL（決定安靜閾值落在哪）
const erb = f => 24.7 * (4.37 * f / 1000 + 1);
const quiet = f => { const k = f / 1000; return 10 ** (Math.min(3.64 * k ** -0.8 - 6.5 * Math.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k ** 4, 90) / 10); };
const midiHz = m => 440 * 2 ** ((m - 69) / 12);

/** roex 聽覺濾波器：每 step 個 ERB 一條 */
function roex(step, fmin, fmax) {
  const e = f => 21.4 * Math.log10(4.37 * f / 1000 + 1), n = Math.ceil((e(fmax) - e(fmin)) / step - 1e-9);
  return Array.from({ length: n }, (_, i) => {
    const fc = (10 ** ((e(fmin) + i * step) / 21.4) - 1) / 4.37 * 1000, p = 4 * fc / erb(fc);
    return { fc, w: f => { const g = p * Math.abs(f - fc) / fc; return (1 + g) * Math.exp(-g); } };
  });
}
/** 半音三角濾波器（MIDI lo..hi） */
function semitones(lo, hi, df) {
  return Array.from({ length: hi - lo + 1 }, (_, i) => {
    const fc = midiHz(lo + i), w = Math.max(fc * (2 ** (1 / 12) - 1), df);
    return { fc, w: f => Math.max(1 - Math.abs(f - fc) / w, 0) };
  });
}

// 實數 FFT：N 點實訊號包成 N/2 點複數，原地運算
const FFT = N => `
const N=${N}u; const H=${N / 2}u; const LOG=${Math.log2(N / 2)}u; const WG=128u;
var<workgroup> z:array<vec2f,${N / 2}>;
var<workgroup> P:array<f32,${N / 2 + 1}>;
fn cm(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
fn cj(a:vec2f)->vec2f{return vec2f(a.x,-a.y);}
fn tw(j:u32)->vec2f{return vec2f(tab[2u*j],tab[2u*j+1u]);}               // exp(-2πi j/N)，j < N/2
fn hann(n:u32)->f32{return select(.5+.5*tab[2u*(n-min(n,H))],.5-.5*tab[2u*min(n,H-1u)],n<H);}
fn rev(i:u32)->u32{return reverseBits(i)>>(32u-LOG);}
fn fft(li:u32){
  for(var s=0u;s<LOG;s++){
    for(var b=li;b<H/2u;b+=WG){
      let k=b&((1u<<s)-1u); let i=((b>>s)<<(s+1u))|k; let j=i+(1u<<s);
      let t=cm(z[j],tw(k*(H>>s))); z[j]=z[i]-t; z[i]+=t;
    }
    workgroupBarrier();
  }
}
fn X(k:u32)->vec2f{                                                      // 第 k 個頻點，0..N/2
  let a=z[k%H]; let b=cj(z[(H-k)%H]); let d=a-b;
  if(k==H){return vec2f(a.x-a.y,0.);}
  return .5*(a+b)+.5*cm(tw(k),vec2f(d.y,-d.x));
}`;

// 頻點梯度 P[k]（dL/d功率）→ 波形梯度，加窗後疊回 gx
const BACK = `
fn back(s:u32,li:u32){
  for(var k=li;k<=H/2u;k+=WG){
    let h=H-k; let m=select(1.,2.,k==0u);
    let c=X(k)*P[k]*m; let d=X(h)*P[h]*m;
    let e=cm(cj(tw(k)),c-cj(d)); let u=c+cj(d)+vec2f(-e.y,e.x);
    if(k>0u){let g=cm(cj(tw(h)),d-cj(c)); z[h]=cj(d+cj(c)+vec2f(-g.y,g.x));}
    z[k]=cj(u);
  }
  workgroupBarrier();
  for(var j=li;j<H;j+=WG){let r=rev(j); if(j<r){let t=z[j]; z[j]=z[r]; z[r]=t;}}
  workgroupBarrier(); fft(li);
  for(var j=li;j<H;j+=WG){gx[s+2u*j]+=z[j].x*hann(2u*j); gx[s+2u*j+1u]-=z[j].y*hann(2u*j+1u);}
}`;

/** 一種解析度的「短時頻譜 → 濾波器組 → 壓縮」。exp = .23 是響度，.5 是振幅 */
class Spectral {
  constructor(gpu, N, hop, bank, { exp = .23, level = LEVEL, floor = bank.map(b => quiet(b.fc)), rate = FS } = {}) {
    Object.assign(this, { gpu, N, hop, B: bank.length, etq: floor, exp });
    const { B } = this, H = N / 2, band = [], bin = [], val = [], full = [];
    let win = 0; for (let n = 0; n < N; n++) win += (.5 - .5 * Math.cos(2 * Math.PI * n / N)) ** 2;
    const at0 = N + 4 * B + 4 * (H + 1);
    bank.forEach(({ w }, b) => {
      const row = Array.from({ length: H + 1 }, (_, k) => { const y = w(k * rate / N); return y > 1e-7 ? y * 2 / (N * win) * level : 0; }), lo = Math.max(row.findIndex(v => v), 0), hi = row.findLastIndex(v => v);
      full.push(row); band.push(lo, hi - lo + 1, at0 + val.length, floor[b]); for (let k = lo; k <= hi; k++) val.push(row[k]);
    });
    for (let k = 0; k <= H; k++) {                                         // 轉置：頻點 → 第一條與最後一條涵蓋它的頻帶
      let lo = full.findIndex(r => r[k]), hi = full.findLastIndex(r => r[k]); if (lo < 0) { lo = 0; hi = -1; }
      bin.push(lo, hi + 1, at0 + val.length, 0); for (let b = lo; b <= hi; b++) val.push(full[b][k]);
    }
    const tab = new Float32Array(at0 + val.length);
    for (let j = 0; j < H; j++) { tab[2 * j] = Math.cos(2 * Math.PI * j / N); tab[2 * j + 1] = -Math.sin(2 * Math.PI * j / N); }
    tab.set(band, N); tab.set(bin, N + 4 * B); tab.set(val, at0);
    this.tab = gpu.buf(tab);
  }

  /** decl：額外的儲存緩衝區（'!' 開頭 = 可寫）；gain2：波形 → 目標單位的功率倍率 */
  code(decl, body, gain2 = 1) {
    const { N, B, exp } = this;
    return `
@group(0) @binding(0) var<uniform> U:vec4u;                              // 起始幀、間隔、結束幀、第 0 幀的起點
@group(0) @binding(1) var<storage,read> tab:array<f32>;
@group(0) @binding(2) var<storage,read> x:array<f32>;
${decl.map((d, i) => `@group(0) @binding(${i + 3}) var<storage,${d.startsWith('!') ? 'read_write' : 'read'}> ${d.replace('!', '')};`).join('\n')}
${FFT(N)}
const B=${B}u; const C=${Math.max(1, Math.floor(128 / B))}u;
var<workgroup> E:array<f32,${B}>; var<workgroup> part:array<f32,128>;
fn band(b:u32)->vec4f{let i=N+4u*b; return vec4f(tab[i],tab[i+1u],tab[i+2u],tab[i+3u]);}
fn loud(E:f32,q:f32)->f32{return pow(q,${exp})*(pow(.5+.5*E/q,${exp})-${.5 ** exp});}
fn dloud(E:f32,q:f32)->f32{return ${exp / 2}*pow(q,${exp - 1})*pow(.5+.5*E/q,${exp - 1});}
fn dloudN(n:f32,q:f32)->f32{return ${exp / 2}*pow(q,${exp - 1})*pow(n*pow(q,${-exp})+${.5 ** exp},${(exp - 1) / exp});}      // 由響度反推
fn load(s:u32,li:u32){                                                    // 波形 → P
  for(var j=li;j<H;j+=WG){z[rev(j)]=vec2f(x[s+2u*j]*hann(2u*j),x[s+2u*j+1u]*hann(2u*j+1u));}
  workgroupBarrier(); fft(li);
  for(var k=li;k<=H;k+=WG){let c=X(k); P[k]=dot(c,c)*${gain2.toExponential()};}
  workgroupBarrier();
}
fn bands(li:u32){                                                         // P → E
  if(li<B*C){let c=li/B; let v=band(li%B); let n=u32(v.y); var s=0.;
    for(var i=n*c/C;i<n*(c+1u)/C;i++){s+=tab[u32(v.z)+i]*P[u32(v.x)+i];} part[li]=s;}
  workgroupBarrier();
  if(li<B){var s=0.; for(var c=0u;c<C;c++){s+=part[li+c*B];} E[li]=s;}
  workgroupBarrier();
}
fn unband(k:u32)->f32{                                                    // part = dL/dE → dL/dP[k]
  let i=N+4u*(B+k); let b0=u32(tab[i]); let b1=u32(tab[i+1u]); let v=u32(tab[i+2u]); var s=0.;
  for(var b=b0;b<b1;b++){s+=part[b]*tab[v+b-b0];} return s*${gain2.toExponential()};
}
${decl.some(d => d.startsWith('!gx')) ? BACK : ''}
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) li:u32){
  let f=U.x+w.x*U.y; if(f>=U.z){return;} let s=f*${this.hop}u+U.w;
  ${body}
}`;
  }

  /** 訊號 y（y[0] = 第 0 幀中心）→ 每幀每帶的激發 E，和選用的逐頻點功率 P */
  async analyse(y, power = false) {
    const { gpu, N, hop, B } = this, F = Math.floor(y.length / hop) + 1, H = N / 2, pad = new Float32Array(y.length + 2 * N);
    pad.set(y, H);
    const x = gpu.buf(pad), out = gpu.buf(F * B * 4), pw = power && gpu.buf(F * (H + 1) * 4);
    const pipe = gpu.pipe(this.code(['!out:array<f32>', ...(power ? ['!pw:array<f32>'] : [])],
      `load(s,li); bands(li); if(li<B){out[f*B+li]=E[li];} ${power ? 'for(var k=li;k<=H;k+=WG){pw[f*(H+1u)+k]=P[k];}' : ''}`));
    gpu.run(this.jobs(pipe, [x, out, ...(power ? [pw] : [])], F, H));
    const r = { F, E: await gpu.read(out), P: power && await gpu.read(pw) };
    for (const b of [x, out, pw]) if (b) b.destroy();
    return r;
  }

  loudness(E) { const { exp, etq, B } = this; return E.map((e, i) => { const q = etq[i % B]; return q ** exp * ((.5 + .5 * e / q) ** exp - .5 ** exp); }); }

  /** 每幀一個工作群組；相鄰幀會寫到同一段 gx，所以分成互不重疊的幾批依序執行（也避開單次派工 65535 的上限） */
  jobs(pipe, bufs, F, origin, stride = Math.ceil(this.N / this.hop)) {
    return Array.from({ length: stride }, (_, j) => this.gpu.job(pipe, [this.gpu.uni(j, stride, F, origin - this.N / 2), this.tab, ...bufs], Math.ceil((F - j) / stride)));
  }
}

// ---------------------------------------------------------------- 目標函數

const SONE = 10 ** .023 - 1;                              // 激發差 1 dB ↔ 響度差 5.4%
const M_JND = (10 ** .05 - 1) / (10 ** .05 + 1);          // 峰谷差 1 dB ↔ 調幅深度 5.75%
const ON = [[0, 4], [12, 2.5], [19, 1.5], [24, 1.2], [28, .8], [31, .8]];   // 旋律音與泛音（半音）→ 權重
const LO = 33, HI = 104;                                  // 半音頻帶範圍（MIDI）

/** 每幀的值 → 該幀前後共 span 幀的總和（到邊界時窗往內移）。誤差都除以它，所以安靜段和大聲段一樣受重視，整首歌可以當一個問題解 */
function around(v, span) {
  const F = v.length, L = Math.min(F, span), c = new Float64Array(F + 1);
  for (let f = 0; f < F; f++) c[f + 1] = c[f] + v[f];
  return v.map((_, f) => { const a = Math.min(Math.max(f - (L >> 1), 0), F - L); return Math.max(c[a + L] - c[a], 1e-12); });
}
const sumRows = (N, B, w = () => 1) => Float64Array.from({ length: N.length / B }, (_, f) => { let s = 0; for (let b = 0; b < B; b++) s += N[f * B + b] * w(f * B + b); return s; });

/** 旋律線（每 10 ms 一個半音或 NaN）→ 長度至少 mn 幀的 [起, 迄, 半音] */
function runs(line, mn) {
  const o = [];
  for (let a = 0, i = 1; i <= line.length; i++) if (i === line.length || line[i] !== line[a]) { if (line[a] === line[a] && i - a >= mn) o.push([a, i, line[a]]); a = i; }
  return o;
}

class Objective {
  /**
   * voc、mix：目標人聲與混音（24 kHz，已正規化成 RMS ≈ 1；[lead] = 第 0 tick）；line：旋律線
   * gain：遊戲裡的增益單位 → 目標單位。
   * 權重依「旋律 > 歌詞 > 伴奏」：人聲佔優的格子最多重 9 倍；多和少罰得一樣重；雜音另外用 extra 算。
   */
  static async create(synth, voc, mix, line, gain, opt = {}) {
    const o = new Objective(), { gpu } = synth;
    Object.assign(o, { gpu, synth, voc, mix, line, g2: gain * gain, terms: {}, losses: {}, lead: 0, sec: 17.3, wVoc: 8, wMel: 1.5, margin: 1.35, share: [1.5, .8, 1.1, .4], wBand: 1, wExtra: 2, wFlutter: 1, use: ['short', 'long', 'semi', 'mod', 'extra', 'flutter'] }, opt);
    const all = o.share.reduce((a, b) => a + b), roex5 = roex(.5, 40, 11000);
    for (const t of o.use) await {
      short: () => o.fit(t, new Spectral(gpu, 512, 240, roex5), o.share[0] / all),
      long: () => o.fit(t, new Spectral(gpu, 2048, 600, roex5), o.share[1] / all),
      semi: () => o.fit(t, new Spectral(gpu, 4096, HOP, semitones(LO, HI, FS / 4096)), o.share[2] / all, true),
      mod: () => o.modulation(o.share[3] / all), extra: () => o.surplus(o.wExtra * SONE), flutter: () => o.flutter(o.wFlutter * SONE * Math.SQRT2 / M_JND),
    }[t]();
    if (o.wBand) await o.bands(o.wBand);
    return o;
  }
  get jobs() { return Object.values(this.terms); }
  get origin() { return this.synth.pad - this.lead; }
  span(hop) { return Math.round(this.sec * FS / hop); }
  pitchAt(f, hop) { const i = Math.min(Math.round((f * hop - this.lead) / 240), this.line.length - 1); return f * hop >= this.lead && (f * hop - this.lead) < this.line.length * 240 ? this.line[i] : NaN; }
  async report() { const r = {}; for (const [k, b] of Object.entries(this.losses)) r[k] = (await this.gpu.read(b)).reduce((a, c) => a + c, 0); return r; }

  /** 各時頻格的目標響度與權重：人聲佔優的格子較重 */
  async target(sp, power) {
    const M = await sp.analyse(this.mix, power), V = await sp.analyse(this.voc), N = sp.loudness(M.E), nv = sp.loudness(V.E), top = .05 * N.reduce((a, b) => Math.max(a, b), 0) + 1e-12;
    return { ...M, N, W: N.map((n, j) => 1 + this.wVoc * Math.min(nv[j] / (n + top), 1) ** 2) };
  }

  /** 響度誤差；melody = 再加上旋律三條件：不能斷、要比競爭音突出、不准多出競爭音 */
  async fit(name, sp, share, melody = false) {
    const { B, hop } = sp, { F, N, W } = await this.target(sp), pitch = new Int32Array(F).fill(-1);
    if (melody) for (let f = 0; f < F; f++) { const m = this.pitchAt(f, hop); if (m === m) { pitch[f] = m - LO; for (const [d, w] of ON) if (pitch[f] + d < B) W[f * B + pitch[f] + d] += w; } }
    const norm = around(sumRows(N, B, j => W[j]), this.span(hop)), weight = W.map((w, j) => w * share / norm[j / B | 0]), decl = [], bufs = [];
    let mel = '';
    if (melody) {
      const tm = around(Float64Array.from(pitch, (p, f) => p < 0 ? 0 : N[f * B + p]), this.span(hop)), mw = new Float32Array(4 * F), k = this.wMel;
      for (let f = 0; f < F; f++) mw.set(pitch[f] < 0 ? [-1, 0, 0, 0] : [pitch[f], .5 * k / tm[f], .35 * k / tm[f], .8 * k / norm[f]], 4 * f);
      decl.push('mel:array<vec4f>'); bufs.push(this.gpu.buf(mw));
      mel = `
  let mw=mel[f]; if(mw.x>=0. && li==0u){
    let p=i32(mw.x); let on=E[p]; let r=.9*want[f*B+u32(p)].x-on; var dp=0.; var l=0.;
    if(r>0.){l+=mw.y*r; dp-=mw.y;}
    var c=1e-9; for(var b=max(p-14,0);b<min(p+12,i32(B));b++){let d=b-p; if(d!=-12&&(d< -1||d>1)){c+=pow(E[b],8.);}}
    let k=${this.margin}*pow(c,.125)-on; if(k>0.){l+=mw.z*k; dp-=mw.z;}
    for(var b=max(p-14,0);b<min(p+12,i32(B));b++){let d=b-p; if(d!=-12&&(d< -1||d>1)){
      let e=E[b]-want[f*B+u32(b)].x; if(e>0.){l+=mw.w*e; part[b]+=mw.w;}
      if(k>0.){part[b]+=mw.z*${this.margin}*pow(E[b],7.)*pow(c,-.875);}}}
    part[p]+=dp; part[127]=l;
  }
  workgroupBarrier();`;
    }
    this.terms[name] = this.distance(name, sp, N, weight, this.synth, F, this.origin, this.g2, decl, bufs, mel);
  }

  /** 寬頻帶包絡：每個八度的響度隨時間怎麼起伏（咬字主要靠它）。多和少罰得一樣重，高頻才不會因為「寧缺勿多」整片變悶 */
  async bands(share) {
    const r = (11500 / 350) ** (1 / 6), oct = Array.from({ length: 6 }, (_, i) => { const a = 350 * r ** i, b = a * r; return { fc: Math.sqrt(a * b), w: f => f >= a && f < b ? 1 : 0 }; });
    const sp = new Spectral(this.gpu, 1024, 480, oct), { B, hop } = sp, { F, N, W } = await this.target(sp), norm = around(sumRows(N, B, j => W[j]), this.span(hop));
    this.terms.band = this.distance('band', sp, N, W.map((w, j) => w * share / norm[j / B | 0]), this.synth, F, this.origin, this.g2);
  }

  /** |響度 − 目標| 加權總和，梯度疊進 gx */
  distance(name, sp, N, weight, { x, gx }, F, origin, g2, decl = [], bufs = [], extra = '') {
    const { gpu } = this, want = new Float32Array(2 * N.length), loss = this.losses[name] = gpu.buf(F * 4);
    for (let j = 0; j < N.length; j++) { want[2 * j] = N[j]; want[2 * j + 1] = weight[j]; }
    return sp.jobs(gpu.pipe(sp.code(['!gx:array<f32>', 'want:array<vec2f>', '!loss:array<f32>', ...decl], `load(s,li); bands(li);
  if(li<B){let r=want[f*B+li]; let n=loud(E[li],band(li).w); let d=n-r.x; E[li]=n;
    part[li]=r.y*sign(d); P[li]=r.y*abs(d);}
  if(li==127u){part[127]=0.;}
  workgroupBarrier();${extra}
  if(li==0u){var l=part[127]; for(var b=0u;b<B;b++){l+=P[b];} loss[f]=l;}
  if(li<B){part[li]*=dloudN(E[li],band(li).w);}
  workgroupBarrier();
  for(var k=li;k<=H;k+=WG){P[k]=unband(k);}
  workgroupBarrier(); back(s,li);`, g2)), [x, gx, gpu.buf(want), loss, ...bufs], F, origin);
  }

  /** 響度包絡的調變（4–128 Hz，每倍頻一帶）：每 tick 重彈的 20 Hz 顆粒感在這裡被罰。做法：32 條響度包絡頭尾相接當成一條訊號，再做一次同樣的分析 */
  async modulation(share) {
    const { gpu, synth, mix } = this, sp = new Spectral(gpu, 256, 60, roex(1, 150, 11000)), { B } = sp, F = Math.floor(mix.length / 60) + 1, L = Math.ceil((F + 256) / 40) * 40, M = L * B / 40;
    const oct = Array.from({ length: 6 }, (_, c) => ({ w: f => f > 4 ? Math.max(1 - Math.abs(Math.log2(f / (4 * 2 ** c))), 0) : 0 }));       // f > 4：最低一格只裝得下包絡的平均值
    const sm = new Spectral(gpu, 128, 40, oct, { exp: .5, level: 6, floor: oct.map(() => 2e-8), rate: 400 });
    const envelope = g => gpu.pipe(sp.code(['!env:array<f32>'], `load(s,li); bands(li); if(li<B){env[li*${L}u+f+128u]=loud(E[li],band(li).w);}`, g));
    const pad = new Float32Array(mix.length + 512); pad.set(mix, 128);
    const x = gpu.buf(L * B * 4), gx = gpu.buf(L * B * 4), ref = gpu.buf(pad); gpu.run(sp.jobs(envelope(1), [ref, x], F, 128));
    const N = sm.loudness((await sm.analyse((await gpu.read(x)).subarray(64))).E).subarray(0, M * 6), row = new Float64Array(L / 40); ref.destroy();
    for (let i = 0; i < N.length; i++) row[(i / 6 | 0) % row.length] += N[i];
    const norm = around(row, this.span(2400)), weight = N.map((_, i) => share / norm[(i / 6 | 0) % row.length]);
    this.clear = [gx];
    this.terms.mod = [sp.jobs(envelope(this.g2), [synth.x, x], F, this.origin), this.distance('mod', sm, N, weight, { x, gx }, M - 2, 64, 1),
      sp.jobs(gpu.pipe(sp.code(['!gx:array<f32>', 'dE:array<f32>'], `load(s,li); bands(li);
  if(li<B){part[li]=dE[li*${L}u+f+128u]*dloud(E[li],band(li).w);} workgroupBarrier();
  for(var k=li;k<=H;k+=WG){P[k]=unband(k);} workgroupBarrier(); back(s,li);`, this.g2)), [synth.x, synth.gx, gx], F, this.origin)];
  }

  /** 目標沒有的聲音：超過目標附近（±2 頻點、±20 ms）10 dB 以上的能量，讓各頻帶多出多少響度 */
  async surplus(share) {
    const { gpu, synth } = this, sp = new Spectral(gpu, 2048, 480, roex(.5, 40, 11000)), { B } = sp, H = 1025, { F, E, P, N, W } = this.extra = await this.target(sp, true);
    const top = 1e-9 * P.reduce((a, b) => Math.max(a, b), 0), D = new Float32Array(P.length), allow = new Float32Array(P.length);
    for (let f = 0; f < F; f++) for (let k = 0; k < H; k++) { let m = 0; for (let j = Math.max(k - 2, 0); j <= Math.min(k + 2, H - 1); j++) { const v = P[f * H + j]; if (v > m) m = v; } D[f * H + k] = m; }
    for (let f = 0; f < F; f++) for (let i = f * H, k = 0; k < H; k++, i++) allow[i] = 10 * Math.max(D[i], f ? D[i - H] : 0, f < F - 1 ? D[i + H] : 0) + top;
    const row = this.weight = sumRows(N, B, j => W[j]), norm = around(row, this.span(480)), want = new Float32Array(2 * F * B), loss = this.losses.extra = gpu.buf(F * 4), g = this.match = gpu.buf(16);
    for (let j = 0; j < F * B; j++) { want[2 * j] = E[j]; want[2 * j + 1] = W[j] * share / (norm[j / B | 0] * SONE); }
    // 先把渲染調到和目標一樣大聲再比（聽的人會自己調音量）；倍率不傳梯度，免得靠堆能量稀釋噪音
    const n = this.mix.length, blocks = Math.ceil(n / 65536), pw = gpu.buf(blocks * 4);
    const energy = gpu.pipe(`@group(0) @binding(0) var<storage,read> x:array<f32>; @group(0) @binding(1) var<storage,read_write> pw:array<f32>;
var<workgroup> a:array<f32,256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) li:u32){
  var s=0.; for(var i=w.x*65536u+li;i<min((w.x+1u)*65536u,${n}u);i+=256u){let v=x[i+${this.origin}u]; s+=v*v;} a[li]=s;
  workgroupBarrier(); if(li==0u){var t=0.; for(var i=0u;i<256u;i++){t+=a[i];} pw[w.x]=t;}
}`), level = gpu.pipe(`@group(0) @binding(0) var<storage,read> pw:array<f32>; @group(0) @binding(1) var<storage,read_write> g:array<f32>;
@compute @workgroup_size(1) fn main(){var s=0.; for(var i=0u;i<${blocks}u;i++){s+=pw[i];} g[0]=1./max(s/${n}.*${this.g2.toExponential()},1e-12);}`);
    this.terms.extra = [gpu.job(energy, [synth.x, pw], blocks), gpu.job(level, [pw, g], 1),
      sp.jobs(gpu.pipe(sp.code(['!gx:array<f32>', 'want:array<vec2f>', '!loss:array<f32>', 'allow:array<f32>', 'g:array<f32>'], `load(s,li);
  for(var k=li;k<=H;k+=WG){P[k]=max(P[k]*g[0]-allow[f*(H+1u)+k],0.);} workgroupBarrier();
  bands(li);
  if(li<B){let r=want[f*B+li]; let q=band(li).w; part[li]=r.y*dloud(r.x+E[li],q); E[li]=r.y*(loud(r.x+E[li],q)-loud(r.x,q));} workgroupBarrier();
  if(li==0u){var l=0.; for(var b=0u;b<B;b++){l+=E[b];} loss[f]=l;}
  for(var k=li;k<=H;k+=WG){if(P[k]>0.){P[k]=unband(k)*g[0];}} workgroupBarrier(); back(s,li);`, this.g2)), [synth.x, synth.gx, gpu.buf(want), loss, gpu.buf(allow), g], F, this.origin)];
  }

  /** 長音的抖動：每條旋律泛音的包絡起伏（約 6–33 Hz）和目標差多少。只看持續 ≥200 ms 的音，略過起音與收尾 */
  async flutter(share) {
    const { gpu, synth } = this, frames = [], cells = [], hz = m => midiHz(m); let at = 0;
    for (const [a, b, m] of runs(this.line, 20)) {
      const i0 = a * 2 + 10, n = b * 2 - 4 - i0; if (n < 16) continue;
      const H = Math.min(10, Math.ceil(5500 / hz(m)) - 1), w = 2 * Math.PI * hz(m) / FS;
      for (let i = 0; i < n; i++) frames.push([i0 + i, H, w, at + i * H]);
      for (let h = 0; h < H; h++) cells.push({ at: at + h, n, H, f: hz(m) * (h + 1), i0 });
      at += n * H;
    }
    if (!cells.length) return;
    frames.sort((p, q) => p[0] % 6 - q[0] % 6);                             // 同一批的幀互不重疊
    const fr = new Uint32Array(4 * frames.length), fv = new Float32Array(fr.buffer), cut = [0, 1, 2, 3, 4, 5, 6].map(j => frames.findIndex(f => f[0] % 6 >= j)).map(j => j < 0 ? frames.length : j);
    frames.forEach(([i, H, w, o], j) => { fr[4 * j] = i * 120 + this.lead + 384 - 360; fr[4 * j + 1] = H; fv[4 * j + 2] = w; fr[4 * j + 3] = o; });
    const Z = gpu.buf(at * 8), FR = gpu.buf(fr), pad = new Float32Array(this.mix.length + 8192); pad.set(this.mix, 384);
    const shader = back => `
@group(0) @binding(0) var<uniform> U:vec4u;
@group(0) @binding(1) var<storage,read> fr:array<vec4u>;
@group(0) @binding(2) var<storage,${back ? 'read_write' : 'read'}> x:array<f32>;
@group(0) @binding(3) var<storage,${back ? 'read' : 'read_write'}> Z:array<vec2f>;
var<workgroup> acc:array<vec2f,1200>;
fn cm(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
@compute @workgroup_size(120) fn main(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) li:u32){
  let i=U.x+w.x+w.y*32768u; if(i>=U.y){return;} let q=fr[i]; let om=bitcast<f32>(q.z); let s=q.x+U.z;
  ${back ? '' : 'var a:array<vec2f,10>;'}
  for(var n=li;n<720u;n+=120u){
    let c=(1.-cos(${2 * Math.PI / 720}*f32(n)))/360.; let an=om*(f32(n)-360.); let z=vec2f(cos(an),-sin(an)); var p=z*c;
    ${back ? 'var g=0.; for(var h=0u;h<q.y;h++){g+=dot(Z[q.w+h],p); p=cm(p,z);} x[s+n]+=g;' : 'for(var h=0u;h<q.y;h++){a[h]+=x[s+n]*p; p=cm(p,z);}'}
  }
  ${back ? '' : `for(var h=0u;h<10u;h++){acc[li*10u+h]=a[h];} workgroupBarrier();
  if(li<q.y){var t=vec2f(); for(var j=0u;j<120u;j++){t+=acc[j*10u+li];} Z[q.w+li]=t;}`}
}`;
    const amp = gpu.pipe(shader(false)), back = gpu.pipe(shader(true)), size = n => [Math.min(n, 32768), Math.ceil(n / 32768)], REF = gpu.buf(pad), all = gpu.uni(0, frames.length, 0, 0);
    gpu.run([gpu.job(amp, [all, FR, REF, Z], ...size(frames.length))]);
    const z = await gpu.read(Z), rel = new Float32Array(at), tot = new Float64Array(this.extra.F), mel = new Float64Array(this.extra.F), sp = roex(.5, 40, 11000), B = sp.length; REF.destroy();
    const mask = new Uint8Array(this.extra.N.length);
    for (const c of cells) {                                                // 目標自己的相對起伏（除以 125 ms 滑動平均）與響度權重
      const A = Float64Array.from({ length: c.n }, (_, i) => Math.sqrt(z[2 * (c.at + i * c.H)] ** 2 + z[2 * (c.at + i * c.H) + 1] ** 2 + 1e-14));
      for (let i = 0; i < c.n; i++) { let s = 0, a = Math.max(i - 12, 0), b = Math.min(i + 13, c.n); for (let j = a; j < b; j++) s += A[j]; rel[c.at + i * c.H] = A[i] / (s / (b - a) + 1e-7) - 1; }
      c.w = (A.reduce((s, v) => s + v * v, 0) / c.n) ** .23 * c.n;
      const f0 = Math.ceil((c.i0 * 120 + this.lead) / 480 - 1e-9), f1 = Math.min(Math.floor(((c.i0 + c.n) * 120 + this.lead) / 480 + 1e-9), this.extra.F - 1); c.f0 = f0 + f1 >> 1;
      for (let f = f0; f <= f1; f++) { tot[f] += c.w / (f1 - f0 + 1); for (let b = 0; b < B; b++) if (Math.abs(sp[b].fc - c.f) < .5 * erb(c.f)) mask[f * B + b] = 1; }
    }
    const { N, W } = this.extra; for (let j = 0; j < N.length; j++) if (mask[j]) mel[j / B | 0] += N[j] * W[j];
    const L = this.span(480), T = around(tot, L), A = around(mel, L), S = around(this.weight, L);      // 旋律泛音佔總響度的比例 × 平均起伏誤差
    const tab = new Uint32Array(4 * cells.length), tv = new Float32Array(tab.buffer), loss = this.losses.flutter = gpu.buf(cells.length * 4);
    cells.forEach((c, j) => { tab.set([c.at, c.n, c.H], 4 * j); tv[4 * j + 3] = share * c.w / T[c.f0] * A[c.f0] / S[c.f0]; });
    const middle = gpu.pipe(`
@group(0) @binding(0) var<storage,read> cell:array<vec4u>;
@group(0) @binding(1) var<storage,read> rel:array<f32>;
@group(0) @binding(2) var<storage,read_write> Z:array<vec2f>;
@group(0) @binding(3) var<storage,read_write> t:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> loss:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=arrayLength(&loss)||id.x>=${cells.length}u){return;} let c=cell[id.x]; let n=i32(c.y); let at=i32(c.x); let H=i32(c.z);
  for(var i=0;i<n;i++){let z=Z[at+i*H]; t[at+i*H].x=sqrt(dot(z,z)+1e-14);}
  var e=0.;
  for(var i=0;i<n;i++){let a=max(i-12,0); let b=min(i+13,n); var s=0.; for(var j=a;j<b;j++){s+=t[at+j*H].x;}
    let A=t[at+i*H].x; let D=s/f32(b-a)+1e-7; let d=A/D-1.-rel[at+i*H]; e+=d*d; t[at+i*H]=vec4f(A,d/D,d*A/(D*D*f32(b-a)),0.);}
  e=sqrt(e/f32(n)+1e-8); let w=bitcast<f32>(c.w); loss[id.x]=w*e;
  for(var i=0;i<n;i++){var g=t[at+i*H].y; for(var j=max(i-12,0);j<min(i+13,n);j++){g-=t[at+j*H].z;} Z[at+i*H]*=w*g/(e*f32(n)*t[at+i*H].x);}
}`);
    this.terms.flutter = [gpu.job(amp, [gpu.uni(0, frames.length, this.origin - 384, 0), FR, synth.x, Z], ...size(frames.length)),
      gpu.job(middle, [gpu.buf(tab), gpu.buf(rel), Z, gpu.buf(at * 16), loss], Math.ceil(cells.length / 16)),
      ...[0, 1, 2, 3, 4, 5].filter(j => cut[j + 1] > cut[j]).map(j => gpu.job(back, [gpu.uni(cut[j], cut[j + 1], this.origin - 384, 0), FR, synth.gx, Z], ...size(cut[j + 1] - cut[j])))];
  }
}
Object.assign(globalThis, { roex, semitones, Spectral, Objective, midiHz, LEVEL, SONE, runs });
