'use strict';
// 電路 → Minecraft Java 存檔（1.20.1、26.2）。直接寫區域檔，不經過遊戲或伺服器；沒有指令方塊、資料包。
const GROUND = -60;                                       // 電路 y = 0 在世界的高度；地面是 y = −62 的雪
// ---------------------------------------------------------------- NBT。數字要帶型別：nb(1) 位元組、ns 短整數、ni 整數、nl 長整數、nf 單精度、nd 倍精度
const [nb, ns, ni, nl, nf, nd] = [1, 2, 3, 4, 5, 6].map(t => v => ({ t, v }));
function nbt(root) {
  let b = new Uint8Array(1 << 16), d = new DataView(b.buffer), n = 0; const enc = new TextEncoder();
  const room = k => { if (n + k > b.length) { const c = new Uint8Array(Math.max(b.length * 2, n + k)); c.set(b); b = c; d = new DataView(b.buffer); } };
  const str = s => { const u = enc.encode(s); room(2 + u.length); d.setUint16(n, u.length); b.set(u, n + 2); n += 2 + u.length; };
  const type = v => typeof v === 'string' ? 8 : Array.isArray(v) ? 9 : v instanceof Int32Array ? 11 : v instanceof BigInt64Array || v instanceof BigUint64Array ? 12 : v.t && 'v' in v ? v.t : 10;
  const put = (v, t) => {
    room(8);
    if (t === 1) d.setInt8(n++, Number(v.v)); else if (t === 2) { d.setInt16(n, v.v); n += 2; } else if (t === 3) { d.setInt32(n, v.v); n += 4; } else if (t === 4) { d.setBigInt64(n, BigInt(v.v)); n += 8; } else if (t === 5) { d.setFloat32(n, v.v); n += 4; } else if (t === 6) { d.setFloat64(n, v.v); n += 8; }
    else if (t === 8) str(v);
    else if (t === 9) { const e = v.length ? type(v[0]) : 0; b[n++] = e; d.setInt32(n, v.length); n += 4; for (const q of v) put(q, e); }
    else if (t === 11) { room(4 + v.length * 4); d.setInt32(n, v.length); n += 4; for (const q of v) { d.setInt32(n, q); n += 4; } }
    else if (t === 12) { room(4 + v.length * 8); d.setInt32(n, v.length); n += 4; for (const q of v) { d.setBigUint64(n, BigInt.asUintN(64, q)); n += 8; } }
    else { for (const [k, q] of Object.entries(v)) { const e = type(q); room(1); b[n++] = e; str(k); put(q, e); } room(1); b[n++] = 0; }
  };
  b[n++] = 10; str(''); put(root, 10);
  return b.subarray(0, n);
}
const squeeze = async (u8, how) => new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(new CompressionStream(how))).arrayBuffer());

// ---------------------------------------------------------------- 方塊狀態
const FULL = { note_block: { powered: 'false' }, repeater: { locked: 'false', powered: 'false' }, rail: { shape: 'east_west', waterlogged: 'false' }, powered_rail: { shape: 'east_west', waterlogged: 'false' }, stone_button: { powered: 'false' }, sticky_piston: { extended: 'false' }, hay_block: { axis: 'y' }, bone_block: { axis: 'y' } };
const HOLLOW = new Set(['air', 'glass', 'glowstone', 'redstone_block', 'redstone_wire', 'repeater', 'rail', 'powered_rail', 'stone_button', 'sticky_piston']);      // 不導電的方塊
const THIN = new Set(['air', 'redstone_wire', 'repeater', 'rail', 'powered_rail', 'stone_button']);                                                                // 上面不能放紅石粉
const SIDES = [['east', 1, 0], ['west', -1, 0], ['south', 0, 1], ['north', 0, -1]];
const parse = s => { const i = s.indexOf('['), name = i < 0 ? s : s.slice(0, i), p = i < 0 || s.endsWith('[]') ? {} : Object.fromEntries(s.slice(i + 1, -1).split(',').map(q => q.split('='))); if (name === 'rail') delete p.powered; return { name, p: { ...FULL[name], ...p } }; };

/** 每塊紅石粉的連接形狀（和遊戲 RedStoneWireBlock 的規則相同）。存檔載入時遊戲不會重算，必須寫對 */
function wires(grid) {
  const { nx, ny, nz, v } = grid, S = grid.names.map(parse), wire = grid.id.get('redstone_wire'), out = new Map(), n0 = S.length, hollow = S.map(s => HOLLOW.has(s.name)), thin = S.map(s => THIN.has(s.name));
  const joins = (k, side) => { const { name, p } = S[k]; return name === 'redstone_wire' || (name === 'repeater' ? (p.facing === 'east' || p.facing === 'west') === (side === 'east' || side === 'west') : name === 'redstone_block' || name === 'stone_button'); };
  for (let i = 0; i < v.length; i++) if (v[i] === wire) {
    const open = hollow[v[i + 1]], dusty = k => S[k].name === 'redstone_wire', c = SIDES.map(([side, dx, dz]) => {
      const j = i + (dx * nz + dz) * ny;
      if (open && !thin[v[j]] && dusty(v[j + 1])) return 'up';
      return joins(v[j], side) || hollow[v[j]] && dusty(v[j - 1]) ? 'side' : 'none';
    });
    const [e, w, s, n] = c.map(q => q !== 'none'); if (!n && !s) { if (!w) c[1] = 'side'; if (!e) c[0] = 'side'; } if (!e && !w) { if (!n) c[3] = 'side'; if (!s) c[2] = 'side'; }
    const key = c.join(); let k = out.get(key); if (k === undefined) { out.set(key, k = S.length); S.push({ name: 'redstone_wire', p: { east: c[0], north: c[3], power: '0', south: c[2], west: c[1] } }); }
    v[i] = k;                                             // 先掃到的已改寫 → 下面比對 wire 時要認得
    if (k >= n0) { hollow[k] = thin[k] = true; }
  }
  return S;
}

// ---------------------------------------------------------------- 區塊與區域檔
async function regionFile(chunks) {
  const head = new DataView(new ArrayBuffer(8192)), parts = [head.buffer]; let at = 2;
  for (const [cx, cz, tag] of chunks) {
    const z = await squeeze(nbt(tag), 'deflate'), k = Math.ceil((z.length + 5) / 4096), b = new Uint8Array(k * 4096), i = 4 * ((cx & 31) + (cz & 31) * 32);
    new DataView(b.buffer).setUint32(0, z.length + 1); b[4] = 2; b.set(z, 5); head.setUint32(i, at << 8 | k); head.setUint32(4096 + i, Math.floor(Date.now() / 1000)); parts.push(b); at += k;
  }
  return new Blob(parts);
}
const byRegion = list => { const m = new Map(); for (const c of list) { const k = `r.${c[0] >> 5}.${c[1] >> 5}.mca`; m.has(k) ? m.get(k).push(c) : m.set(k, [c]); } return m; };

function chunkTags(grid, data) {
  const S = wires(grid), tag = S.map(({ name, p }) => ({ Name: 'minecraft:' + name, ...(Object.keys(p).length ? { Properties: p } : {}) })), extra = tag.push({ Name: 'minecraft:bedrock' }) - 1, dirt = tag.push({ Name: 'minecraft:dirt' }) - 1, grass = tag.push({ Name: 'minecraft:grass_block', Properties: { snowy: 'false' } }) - 1, biomes = { palette: ['minecraft:plains'] }, list = [];
  const { x0, y0, z0, nx, ny, nz, v } = grid;
  for (let cx = x0 / 16; cx < (x0 + nx) / 16; cx++) for (let cz = Math.floor(z0 / 16); cz < (z0 + nz) / 16; cz++) {
    const sections = [];
    for (let sy = -4; sy < 20; sy++) {
      const pal = [], at = new Map(), idx = new Uint16Array(4096), use = k => { let i = at.get(k); if (i === undefined) { at.set(k, i = pal.length); pal.push(k); } return i; };
      if (sy > -3) { sections.push({ Y: nb(sy), block_states: { palette: [tag[0]] }, biomes }); continue; }
      for (let y = 0, o = 0; y < 16; y++) { const wy = sy * 16 + y, gy = wy - GROUND; for (let z = 0; z < 16; z++) for (let x = 0; x < 16; x++, o++) { const X = cx * 16 + x, Z = cz * 16 + z; let k = grid.has(X, gy, Z) ? v[grid.at(X, gy, Z)] : 0; if (!k && wy < -61) k = wy === -64 ? extra : wy === -63 ? dirt : grass; idx[o] = use(k); } }
      const bs = { palette: pal.map(k => tag[k]) };
      if (pal.length > 1) { const w = Math.max(4, 32 - Math.clz32(pal.length - 1)), per = 64 / w | 0, d = new BigUint64Array(Math.ceil(4096 / per)), lohi = new Uint32Array(d.buffer); for (let i = 0; i < 4096; i++) { const s = (i % per) * w, q = 2 * (i / per | 0); if (s < 32) { lohi[q] |= idx[i] << s; if (s + w > 32) lohi[q + 1] |= idx[i] >>> 32 - s; } else lohi[q + 1] |= idx[i] << s - 32; } bs.data = d; }
      sections.push({ Y: nb(sy), block_states: bs, biomes });
    }
    list.push([cx, cz, { DataVersion: ni(data), xPos: ni(cx), zPos: ni(cz), yPos: ni(-4), Status: 'minecraft:full', LastUpdate: nl(0), InhabitedTime: nl(0), sections, block_entities: [], block_ticks: [], fluid_ticks: [], Heightmaps: {}, structures: { References: {}, starts: {} } }]);
  }
  return list;
}

// ---------------------------------------------------------------- 存檔其餘檔案
function saveFiles(version, data, name) {
  const spawn = [START - 1, RAIL_Y + GROUND, -2], noise = (settings, biome_source) => ({ type: 'minecraft:noise', settings, biome_source });
  const gen = { bonus_chest: nb(0), seed: nl(1), [data > 4000 ? 'generate_structures' : 'generate_features']: nb(0), dimensions: {
    'minecraft:overworld': { type: 'minecraft:overworld', generator: { type: 'minecraft:flat', settings: { features: nb(0), lakes: nb(0), biome: 'minecraft:plains', layers: [{ block: 'minecraft:bedrock', height: ni(1) }, { block: 'minecraft:dirt', height: ni(1) }, { block: 'minecraft:grass_block', height: ni(1) }], structure_overrides: [] } } },
    'minecraft:the_nether': { type: 'minecraft:the_nether', generator: noise('minecraft:nether', { type: 'minecraft:multi_noise', preset: 'minecraft:nether' }) },
    'minecraft:the_end': { type: 'minecraft:the_end', generator: noise('minecraft:end', { type: 'minecraft:the_end' }) } } };
  const D = { DataVersion: ni(data), version: ni(19133), Version: { Id: ni(data), Name: version, Series: 'main', Snapshot: nb(0) }, LevelName: name, GameType: ni(1), allowCommands: nb(1), initialized: nb(1), WasModded: nb(0), Time: nl(0), LastPlayed: nl(Date.now()), DataPacks: { Enabled: ['vanilla'], Disabled: [] } };
  if (data < 4000) return { 'level.dat': { Data: { ...D, Difficulty: nb(0), hardcore: nb(0), DayTime: nl(6000), raining: nb(0), thundering: nb(0), clearWeatherTime: ni(1e6), SpawnX: ni(spawn[0]), SpawnY: ni(spawn[1]), SpawnZ: ni(spawn[2]), SpawnAngle: nf(-90), WorldGenSettings: gen, DragonFight: { NeedsStateScanning: nb(1), DragonKilled: nb(0), PreviouslyKilled: nb(0) },
    GameRules: { doDaylightCycle: 'false', doWeatherCycle: 'false', doMobSpawning: 'false', doPatrolSpawning: 'false', doTraderSpawning: 'false', doInsomnia: 'false', randomTickSpeed: '0', spawnRadius: '0' } } } };
  const dat = d => ({ data: d, DataVersion: ni(data) }), M = 'minecraft:';
  return { 'level.dat': { Data: { ...D, difficulty_settings: { difficulty: 'peaceful', hardcore: nb(0), locked: nb(0) }, spawn: { pos: Int32Array.from(spawn), pitch: nf(0), yaw: nf(-90), dimension: 'minecraft:overworld' } } },
    'data/minecraft/world_gen_settings.dat': dat(gen), 'data/minecraft/weather.dat': dat({ rain_time: ni(0), raining: nb(0), thundering: nb(0), thunder_time: ni(0), clear_weather_time: ni(1e6) }),
    'data/minecraft/world_clocks.dat': dat({ [M + 'overworld']: { total_ticks: nl(6000) }, [M + 'the_end']: { total_ticks: nl(0) } }),
    'data/minecraft/game_rules.dat': dat({ [M + 'advance_time']: nb(0), [M + 'advance_weather']: nb(0), [M + 'spawn_mobs']: nb(0), [M + 'spawn_patrols']: nb(0), [M + 'spawn_wandering_traders']: nb(0), [M + 'spawn_phantoms']: nb(0), [M + 'random_tick_speed']: ni(0), [M + 'respawn_radius']: ni(0) }) };
}

/** 音符 → { 路徑: Blob }（存檔資料夾的內容） */
async function buildWorld(notes, T, version, name, onStep = () => {}) {
  const { data } = VERSIONS[version], dir = data > 4000 ? 'dimensions/minecraft/overworld/' : '', files = {}, grid = circuit(notes, T), regions = [...byRegion(chunkTags(grid, data))];
  for (const [i, [f, list]] of regions.entries()) { files[`${dir}region/${f}`] = await regionFile(list); onStep((i + 1) / regions.length); }
  const cart = { id: 'minecraft:minecart', Pos: [nd(START + .5), nd(RAIL_Y + GROUND + .0625), nd(.5)], Motion: [nd(0), nd(0), nd(0)], Rotation: [nf(0), nf(0)], UUID: crypto.getRandomValues(new Int32Array(4)), Silent: nb(1), Invulnerable: nb(0), OnGround: nb(0), Air: ns(300), Fire: ns(-1), PortalCooldown: ni(0) }, cx = START >> 4;
  files[`${dir}entities/r.${cx >> 5}.0.mca`] = await regionFile([[cx, 0, { DataVersion: ni(data), Position: Int32Array.of(cx, 0), Entities: [cart] }]]);
  for (const [f, tag] of Object.entries(saveFiles(version, data, name))) files[f] = new Blob([await squeeze(nbt(tag), 'gzip')]);
  return files;
}

/** { 路徑: Blob } → ZIP（只打包不再壓縮，區域檔本來就壓過） */
async function zip(files) {
  const T = new Uint32Array(256).map((_, i) => { for (let k = 0; k < 8; k++) i = i & 1 ? i >>> 1 ^ 0xEDB88320 : i >>> 1; return i; }), parts = [], dir = [], enc = new TextEncoder(); let at = 0, size = 0;
  for (const [path, blob] of Object.entries(files)) {
    const u = new Uint8Array(await blob.arrayBuffer()), n = enc.encode(path); let c = -1; for (const v of u) c = T[(c ^ v) & 255] ^ c >>> 8; c = ~c >>> 0;
    const now = new Date(), time = now.getHours() << 11 | now.getMinutes() << 5 | now.getSeconds() >> 1, date = now.getFullYear() - 1980 << 9 | now.getMonth() + 1 << 5 | now.getDate();
    const common = d => { d.setUint16(0, 20, true); d.setUint16(2, 0x800, true); d.setUint16(4, 0, true); d.setUint16(6, time, true); d.setUint16(8, date, true); d.setUint32(10, c, true); d.setUint32(14, u.length, true); d.setUint32(18, u.length, true); d.setUint16(22, n.length, true); };
    const h = new Uint8Array(30), e = new Uint8Array(46); new DataView(h.buffer).setUint32(0, 0x04034b50, true); common(new DataView(h.buffer, 4)); const v = new DataView(e.buffer); v.setUint32(0, 0x02014b50, true); v.setUint16(4, 20, true); common(new DataView(e.buffer, 6)); v.setUint32(42, at, true);
    parts.push(h, n, blob); dir.push(e, n); at += 30 + n.length + u.length; size += 46 + n.length;
  }
  const end = new DataView(new ArrayBuffer(22)), k = dir.length / 2; end.setUint32(0, 0x06054b50, true); end.setUint16(8, k, true); end.setUint16(10, k, true); end.setUint32(12, size, true); end.setUint32(16, at, true);
  return new Blob([...parts, ...dir, end.buffer], { type: 'application/zip' });
}
Object.assign(globalThis, { buildWorld, zip, nbt, GROUND });
