'use strict';
const $ = id => document.getElementById(id), ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/', MODEL = 'https://huggingface.co/seanghay/uvr_models/resolve/main/Kim_Vocal_2.onnx', MODEL_BYTES = 66759214;
const zh = document.documentElement.lang === 'zh-Hant', L = (z, en) => zh ? z : en;
const state = { sounds: {}, files: {}, busy: false };

// ---------------------------------------------------------------- 瀏覽器裡的快取（音色、模型）
const db = new Promise((ok, no) => { const r = indexedDB.open('noteblock', 1); r.onupgradeneeded = () => r.result.createObjectStore('kv'); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
const kv = async (mode, f) => { const s = (await db).transaction('kv', mode).objectStore('kv'), r = f(s); return new Promise((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); }); };
const load = k => kv('readonly', s => s.get(k)).catch(() => undefined), save = (k, v) => kv('readwrite', s => s.put(v, k)).catch(() => {});

// ---------------------------------------------------------------- 音色：從使用者選的資料夾裡依雜湊找
const NEED = new Map(Object.values(VERSIONS).flatMap(v => Object.entries(v.sounds).map(([n, h]) => [h, n])));
const missing = v => Object.values(VERSIONS[v].sounds).filter(h => !state.sounds[h]).length;
async function takeSounds(files) {
  for (const f of files) if (NEED.has(f.name)) {
    const u = new Uint8Array(await f.arrayBuffer()), h = [...new Uint8Array(await crypto.subtle.digest('SHA-1', u))].map(b => b.toString(16).padStart(2, '0')).join('');
    if (h === f.name) state.sounds[h] = u;
  }
  await save('sounds', state.sounds); refresh();
}
async function loadBundledSounds(version) {
  if (!missing(version)) return true;
  state.loadingSounds = true; refresh();
  try {
    const entries = Object.entries(VERSIONS[version].sounds).filter(([, h]) => !state.sounds[h]);
    await Promise.all(entries.map(async ([name, h]) => {
      const r = await fetch(`sounds/${version}/${name}.ogg`);
      if (!r.ok) throw new Error(`${name}.ogg (${r.status})`);
      state.sounds[h] = new Uint8Array(await r.arrayBuffer());
    }));
    await save('sounds', state.sounds);
    return true;
  } catch (e) {
    console.warn('Bundled sounds unavailable, falling back to folder picker:', e);
    return false;
  } finally {
    state.loadingSounds = false; refresh();
  }
}
async function rawSounds(version) {
  const raw = {};
  for (const [name, h] of Object.entries(VERSIONS[version].sounds)) { const u = state.sounds[h], rate = oggRate(u), b = await new OfflineAudioContext(1, 1, rate).decodeAudioData(u.slice().buffer); raw[name] = { y: b.getChannelData(0), rate }; }
  return raw;
}

// ---------------------------------------------------------------- 音檔與分離
async function decode(file) {
  let b; try { b = await new OfflineAudioContext(2, 1, SR).decodeAudioData(await file.arrayBuffer()); } catch { throw new Error(L(`瀏覽器讀不懂「${file.name}」，請換成 MP3、WAV、M4A 或 FLAC`, `Cannot decode ${file.name}. Try MP3, WAV, M4A or FLAC.`)); }
  const from = Math.max(+$('from').value || 0, 0), to = +$('to').value || Infinity, cut = c => b.getChannelData(Math.min(c, b.numberOfChannels - 1)).slice(from * SR, Math.min(to * SR, b.length));
  if (to <= from || from * SR >= b.length) throw new Error(L('起訖秒數不對', 'Invalid start/end time'));
  return [cut(0), cut(1)];
}
async function model(note) {
  let m = await load('model'); if (m?.byteLength === MODEL_BYTES) return m;
  const r = await fetch(MODEL).catch(() => null); if (!r?.ok) throw new Error(L('人聲分離模型下載失敗，請檢查網路，或改用「我有分軌」', 'Could not download the vocal model. Check your connection or choose separate stems.'));
  const u = new Uint8Array(MODEL_BYTES); let n = 0; for (const s = r.body.getReader(); ;) { const { done, value } = await s.read(); if (done) break; if (n + value.length > MODEL_BYTES) throw new Error(L('模型檔大小不對', 'Unexpected model file size')); u.set(value, n); n += value.length; note(n / MODEL_BYTES); }
  if (n !== MODEL_BYTES) throw new Error(L('模型下載不完整，請再試一次', 'Incomplete model download. Please retry.'));
  await save('model', u.buffer); return u.buffer;
}
async function vocals(ch, step) {
  if (!globalThis.ort) await new Promise((ok, no) => { const s = document.createElement('script'); s.src = ORT + 'ort.webgpu.min.js'; s.onload = ok; s.onerror = () => no(new Error('分離元件載入失敗，請檢查網路，或改用「我有分軌」')); document.head.append(s); });
  ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1;
  const m = await model(p => step(L('下載人聲分離模型（只有第一次）', 'Downloading vocal model (first use only)'), p)); step(L('分離人聲', 'Separating vocals'), 0);
  const s = await ort.InferenceSession.create(m, { executionProviders: ['webgpu'] });
  try { return await separate(s, ch, p => step(L('分離人聲', 'Separating vocals'), p)); } finally { await s.release(); }
}

// ---------------------------------------------------------------- 主流程
const mono = ([a, b]) => a.map((v, i) => (v + b[i]) / 2);
async function convert() {
  const version = $('version').value, mode = $('mode').value, t0 = performance.now(), time = {}; let lap = t0; const mark = k => { const t = performance.now(); time[k] = (t - lap) / 1000; lap = t; };
  const gpu = await GPU.open(); let v, b;
  step(L('讀取音檔', 'Reading audio'), 0);
  if (mode === 'stems') { v = mono(await decode(state.files.voc)); b = mono(await decode(state.files.bg)); }
  else { const ch = await decode(state.files.song), m = mono(ch); v = mode === 'inst' ? new Float32Array(m.length) : await vocals(ch, step); b = m.map((x, i) => x - v[i]); }
  if (b.length / SR > 600) throw new Error(L('目前最長 10 分鐘，請用起訖秒數取一段', 'Maximum duration is 10 minutes. Select a shorter time range.'));
  mark('分離'); step(L('分析旋律', 'Analyzing melody'), 0); const song = await prepare(resample(v, SR, FS), resample(b, SR, FS)); mark('前處理');
  step(L('準備音色', 'Preparing notes'), 0); const bank = await makeBank(await rawSounds(version)), T = Math.ceil(song.voc.length / HOP), hall = new Hall(T); mark('音色');
  const board = await solve(gpu, bank, hall, song, { onStep: async (i, n) => { step(L('挑選音符', 'Fitting notes'), i / n); await breathe(); } }); mark('求解');
  step(L('排列電路', 'Arranging redstone'), 0); await balance(gpu, bank, hall, board); const notes = listNotes(bank, hall, board); if (!notes.length) throw new Error(L('沒有產生任何音符', 'No notes were produced. Try a different input.'));
  const sound = wav(await preview(gpu, bank, hall, board)); mark('試聽');
  step(L('寫入世界', 'Writing world'), 0); const name = ($('name').value.trim() || 'Note Block Song').slice(0, 60), folder = name.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').replace(/[. ]+$/, '') || 'world', files = await buildWorld(notes, T, version, name, p => step(L('寫入世界', 'Writing world'), p));
  const pack = await zip(Object.fromEntries(Object.entries(files).map(([k, f]) => [`${folder}/${k}`, f]))); mark('世界'); gpu.dev.destroy();
  const voices = board.voices.subarray(0, T), slider = clamp(Math.floor(100 / (3 * sound.loud)), 1, 100);
  return { notes, T, version, pack, folder, sound, slider, time, seconds: (performance.now() - t0) / 1000, voices: [voices.reduce((a, c) => a + c, 0) / T, Math.max(...voices)] };
}

// ---------------------------------------------------------------- 畫面
const step = (text, p) => { $('stage').textContent = text; $('bar').style.width = 100 * p + '%'; $('pct').textContent = p ? Math.round(100 * p) + '%' : ''; };
function refresh() {
  const mode = $('mode').value, v = $('version').value, n = missing(v), loading = !!state.loadingSounds, ready = mode === 'stems' ? state.files.voc && state.files.bg : state.files.song;
  $('one').hidden = mode === 'stems'; $('two').hidden = mode !== 'stems'; $('sounds').hidden = !n || loading; $('have').hidden = !!n || loading;
  for (const k of ['song', 'voc', 'bg']) $(k + 'Name').textContent = state.files[k]?.name ?? '';
  $('go').disabled = state.busy || loading || !ready || !!n; $('why').textContent = state.busy ? '' : loading ? L('載入音色中…', 'Loading sounds…') : !ready ? L('先選音檔', 'Choose an audio file') : n ? L('還需要 Minecraft 音色', 'Select the Minecraft assets folder') : '';
}
async function start() {
  state.busy = true; refresh(); $('error').hidden = $('result').hidden = true; $('progress').hidden = false;
  try {
    const r = state.result = await convert(); for (const u of state.urls ?? []) URL.revokeObjectURL(u);
    const [a, z] = state.urls = [r.sound.blob, r.pack].map(b => URL.createObjectURL(b));
    $('audio').src = a; $('save').href = z; $('save').download = r.folder + '.zip'; $('save').textContent = L(`下載世界（${(r.pack.size / 1e6).toFixed(1)} MB）`, `Download world (${(r.pack.size / 1e6).toFixed(1)} MB)`); $('slider').textContent = r.slider + '%'; $('ver').textContent = r.version;
    $('facts').textContent = L(`${Math.floor(r.T / 1200)} 分 ${Math.round(r.T / 20 % 60)} 秒 · ${r.notes.length.toLocaleString()} 顆音符盒 · 同時發聲平均 ${Math.round(r.voices[0])}、最多 ${r.voices[1]} · 用了 ${Math.round(r.seconds)} 秒`, `${Math.round(r.T / 20)} s · ${r.notes.length.toLocaleString()} note blocks · ${Math.round(r.voices[0])} avg / ${r.voices[1]} peak voices · ${Math.round(r.seconds)} s processing`);
    $('result').hidden = false;
  } catch (e) { console.error(e); $('error').textContent = e.message || String(e); $('error').hidden = false; }
  $('progress').hidden = true; state.busy = false; refresh();
}
const pick = (k, f) => { if (!f || state.busy) return; state.files[k] = f; if (k === 'song' || k === 'voc' && !$('name').value) $('name').value = f.name.replace(/\.[^.]+$/, ''); refresh(); };
async function walk(e) { if (e.isFile) return NEED.has(e.name) ? [await new Promise((a, b) => e.file(a, b))] : []; const r = e.createReader(), o = []; for (; ;) { const l = await new Promise((a, b) => r.readEntries(a, b)); if (!l.length) return o; for (const q of l) o.push(...await walk(q)); } }

for (const k of ['song', 'voc', 'bg']) $(k).onchange = e => pick(k, e.target.files[0]);
$('assets').onchange = async e => { await takeSounds(e.target.files); if (missing($('version').value)) alertSounds(); };
const alertSounds = () => { $('error').textContent = !zh ? `Missing ${missing($('version').value)} sound files for ${$('version').value}. Install and launch this exact version first, then select assets/objects.` : `這個資料夾裡還缺 ${missing($('version').value)} 個 ${$('version').value} 的音檔。請先在啟動器安裝並開過一次這個版本，再選 .minecraft\\assets\\objects。`; $('error').hidden = false; };
$('mode').onchange = refresh; $('version').onchange = () => { refresh(); loadBundledSounds($('version').value); }; $('go').onclick = start;
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', async e => {
  e.preventDefault(); const it = [...e.dataTransfer.items].map(i => i.webkitGetAsEntry?.()), dir = it.find(q => q?.isDirectory), f = e.dataTransfer.files[0];
  if (dir) { await takeSounds(await walk(dir)); if (missing($('version').value)) alertSounds(); } else pick($('mode').value === 'stems' ? e.target.closest?.('#bgBox') ? 'bg' : 'voc' : 'song', f);
});
addEventListener('beforeunload', e => { if (state.busy) e.preventDefault(); });
(async () => { state.sounds = await load('sounds') ?? {}; if (!navigator.gpu) { $('error').textContent = L('這個瀏覽器沒有 WebGPU，請用電腦版 Chrome 或 Edge 開啟。', 'WebGPU is unavailable here. Open in up-to-date desktop Chrome or Edge.'); $('error').hidden = false; } await loadBundledSounds($('version').value); })();
