'use strict';
// 音色字典的兩個核心運算，波形求解和起始解（NMF）共用：
//   render：x[n] = Σ A[t,k]·s_k[n − pos_t]        adjoint：G[t,k] = Σ x[pos_t + n]·s_k[n]
// 音色依長度由長到短排、四個一組交錯存放；位置一律對齊 4 個樣本，所以全程用 vec4。
class Synth {
  constructor(gpu, waves, T, hop, pad, tail) {
    Object.assign(this, { gpu, T, K: Math.ceil(waves.length / 4) * 4, hop, pad });
    this.order = waves.map((_, k) => k).sort((a, b) => waves[b].length - waves[a].length || a - b);
    const Kg = this.Kg = this.K / 4, grp = new Uint32Array(2 * Kg);
    let n = 0;
    for (let q = 0; q < Kg; q++) { grp[2 * q] = n * 4; n += grp[2 * q + 1] = Math.ceil(waves[this.order[4 * q]].length / 4); }
    const S = new Float32Array(n * 16);
    this.order.forEach((k, i) => {
      const g = i >> 2; S.set(waves[k], (grp[2 * g] + (i & 3) * grp[2 * g + 1]) * 4);
    });
    this.lmax = grp[1] * 4;
    this.n = Math.ceil((pad + T * hop + tail) / 4) * 4;
    this.S = gpu.buf(S); this.grp = gpu.buf(grp); this.pos = gpu.buf(T * 4);
    this.x = gpu.buf(this.n * 4); this.gx = gpu.buf((this.n + this.lmax + 64) * 4); this.G = gpu.buf(T * this.K * 4);
    this.start = gpu.buf((T + 1) * 4);
    const U = gpu.uni(T, Kg, pad / 4, hop / 4, this.lmax / 4, 0, 0, 0);
    const head = `struct P{T:u32,Kg:u32,pad:u32,hop:u32,lmax:u32}
@group(0) @binding(0) var<uniform> U:P;
@group(0) @binding(1) var<storage,read> S:array<vec4f>;
@group(0) @binding(2) var<storage,read> grp:array<vec2u>;
@group(0) @binding(3) var<storage,read> pos:array<u32>;`;
    this.renderPipe = gpu.pipe(`${head}
@group(0) @binding(4) var<storage,read> start:array<u32>;
@group(0) @binding(5) var<storage,read> ent:array<vec2u>;
@group(0) @binding(6) var<storage,read_write> x:array<vec4f>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3u){
  let m=id.x; if(m>=arrayLength(&x)){return;}
  var a=vec4f(); var t=i32(min(U.T,(max(m,U.pad)-U.pad)/U.hop+2u))-1;
  for(;t>=0;t--){
    let p=pos[t]; if(p>m){continue;}
    let j=m-p; if(j>=U.lmax){break;}
    for(var e=start[t];e<start[t+1];e++){
      let k=ent[e].x; let g=grp[k>>2u]; if(j>=g.y){break;}
      a+=bitcast<f32>(ent[e].y)*S[g.x+g.y*(k&3u)+j];
    }
  }
  x[m]=a;
}`);
    const each = f => [0, 1].map(f).join('');
    this.adjointPipe = gpu.pipe(`${head}
@group(0) @binding(4) var<storage,read> gx:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> G:array<vec4f>;
@group(0) @binding(6) var<uniform> O:vec4u;
fn at(t:u32)->u32{return pos[min(t,U.T-1u)];}
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) li:u32){
  let q=w.x; let t=O.x+(w.y*32u+li)*2u; if(t>=U.T){return;}
  let b=grp[q].x; let L=grp[q].y;
  ${each(i => `let p${i}=at(t+${i}u); var g${i}=vec4f();`)}
  for(var j=0u;j<L;j++){
    let c=b+j; let M=mat4x4f(S[c],S[c+L],S[c+2u*L],S[c+3u*L]);
    ${each(i => `g${i}+=gx[p${i}+j]*M;`)}
  }
  ${each(i => `if(t+${i}u<U.T){G[(t+${i}u)*U.Kg+q]=g${i};}`)}
}`);
    this.U = U;
    // 一次只做 512 個 tick：波形留在 GPU 快取裡（整首歌一次派工會慢十幾倍）
    this.adjointJob = Array.from({ length: Math.ceil(T / 512) }, (_, i) => gpu.job(this.adjointPipe, [U, this.S, this.grp, this.pos, this.gx, this.G, gpu.uni(i * 512, 0, 0, 0)], Kg, Math.ceil(Math.min(T - i * 512, 512) / 64)));
  }

  /** 每個 tick 起音的樣本位置（0 = 歌曲開頭） */
  place(pos) { const p = new Uint32Array(this.T); for (let t = 0; t < this.T; t++) p[t] = (this.pad + pos[t]) / 4; this.gpu.write(this.pos, p); }

  /** 稠密增益 X[t·K + k]（k = 排序後的編號）→ 只上傳非零項 */
  load(X) {
    const { T, K, gpu } = this, start = new Uint32Array(T + 1), key = this.key ??= new Uint32Array(2 * T * K), val = this.val ??= new Float32Array(key.buffer);
    let n = 0;
    for (let t = 0, i = 0; t < T; t++) { for (let k = 0; k < K; k++, i++) if (X[i] > 0) { key[2 * n] = k; val[2 * n + 1] = X[i]; n++; } start[t + 1] = n; }
    if (!(n <= this.cap)) { this.cap = Math.ceil(n * 1.3) + 1024; this.ent?.destroy(); this.ent = gpu.buf(this.cap * 8); this.renderJob = gpu.job(this.renderPipe, [this.U, this.S, this.grp, this.pos, this.start, this.ent, this.x], Math.ceil(this.n / 1024)); }
    gpu.write(this.start, start);
    if (n) gpu.write(this.ent, key.subarray(0, 2 * n));
  }

  free() { for (const b of [this.S, this.grp, this.pos, this.x, this.gx, this.G, this.start, this.ent]) b?.destroy(); }
}
globalThis.Synth = Synth;
