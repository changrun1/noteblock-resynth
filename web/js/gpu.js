'use strict';
// WebGPU 的薄包裝：緩衝區、管線、派工、讀回。沒有其他相依。
class GPU {
  static async open(gpu = globalThis.navigator?.gpu) {
    const ad = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!ad) throw new Error('這個瀏覽器沒有可用的 WebGPU，請用最新版 Chrome 或 Edge');
    const requiredLimits = {};
    for (const k of ['maxComputeWorkgroupStorageSize', 'maxStorageBufferBindingSize', 'maxBufferSize', 'maxStorageBuffersPerShaderStage']) requiredLimits[k] = ad.limits[k];
    const g = new GPU();
    g.dev = await ad.requestDevice({ requiredLimits });
    g.name = [ad.info?.vendor, ad.info?.architecture].filter(Boolean).join(' ');
    g.dev.addEventListener?.('uncapturederror', e => { g.error ??= e.error; console.error(e.error.message); });
    g.dev.lost.then(i => { if (i.reason !== 'destroyed') g.error ??= new Error('GPU 中斷：' + i.message); });
    return g;
  }

  /** 位元組數或 TypedArray → 儲存緩衝區 */
  buf(data) {
    const size = Math.max(16, Math.ceil((typeof data === 'number' ? data : data.byteLength) / 16) * 16);
    const b = this.dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    if (typeof data !== 'number') this.write(b, data);
    return b;
  }

  uni(...v) {
    const b = this.dev.createBuffer({ size: Math.ceil(v.length / 4) * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.dev.queue.writeBuffer(b, 0, Uint32Array.from(v));
    return b;
  }

  write(b, data, at = 0) { this.dev.queue.writeBuffer(b, at, data.buffer, data.byteOffset, data.byteLength); }

  pipe(code) {
    return this.dev.createComputePipeline({ layout: 'auto', compute: { module: this.dev.createShaderModule({ code }), entryPoint: 'main' } });
  }

  /** 固定的一次派工：管線 + 綁定 + 工作群組數 */
  job(pipe, bufs, x, y = 1, z = 1) {
    const bind = this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    return { pipe, bind, x, y, z };
  }

  run(jobs, clear = []) {
    const e = this.dev.createCommandEncoder();
    for (const b of clear) e.clearBuffer(b);
    const p = e.beginComputePass();
    for (const j of jobs.flat(Infinity)) { p.setPipeline(j.pipe); p.setBindGroup(0, j.bind); p.dispatchWorkgroups(j.x, j.y, j.z); }
    p.end();
    this.dev.queue.submit([e.finish()]);
  }

  async read(b, Type = Float32Array, bytes = b.size, at = 0) {
    if (this.error) throw this.error;
    const r = this.dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = this.dev.createCommandEncoder();
    e.copyBufferToBuffer(b, at, r, 0, bytes);
    this.dev.queue.submit([e.finish()]);
    await r.mapAsync(GPUMapMode.READ);
    const out = new Type(r.getMappedRange().slice(0));
    r.destroy();
    if (this.error) throw this.error;
    return out;
  }
}
globalThis.GPU = GPU;
