'use strict';
// 礦車大廳的幾何與電路，和原版 noteblock/cart_hall.py 逐格相同（tests 有核對）。
// 聽者坐礦車以 0.4 格/gt 前進；每 3 格一欄、4 欄 15 步 = 30 gt = 12 格，紅石波前和礦車同速。
// 偶數 tick 響軌道下方的地板，奇數 tick 響兩側的牆；音量只由音符盒離耳朵多遠決定。
const ROWS = [4, 4, 4, 3], ROW_Y = [[9, 6, 3, 0], [15, 12, 18, 21]], ZT = 6;
const SEGS = [[[1, 13], [15, 29], [31, 45]], [[ZT + 1, ZT + 13], [ZT + 15, ZT + 29], [ZT + 31, 47]]];
const RAIL_Y = 13, FEET = RAIL_Y + .0625 - .35, EYE = FEET + 1.62, LAG = 1.6, MAX_DIST = 48, PAN = .1913;
const SAND = [[8, 12, 17, 23, 31, 41], [9, 13, 18, 25, 33, 43]];     // 可放沙子（小鼓）的 |z|，上下列交錯
const REPS = [4, 4, 4, 4, 4, 4, 4], XS = -17, START = XS - REPS.length - 7, LAUNCH = 8, FIRST = 2 * 28 + 14;
const BASE = 'spruce_planks', FLOOR = 'dirt', TRUNK = 'dark_oak_planks';

/** 第 k 步（= tick >> 1）在哪一欄、哪一列 */
const cell = k => { const c = Math.floor(k / 15), r = k % 15; return [3 * (4 * c + (r >> 2)), r & 3]; };

/** 相對耳朵的座標 → [左耳, 右耳] 增益；面向 +x。公式與遊戲附的 OpenAL Soft 1.21.1 實測一致 */
function hear(dx, dy, dz) {
  const d = Math.sqrt(dx * dx + dy * dy + dz * dz); let az = Math.abs(Math.atan2(dz, dx));
  if (az < Math.PI / 2) az = Math.min(az * 1.5, Math.PI / 2);
  const h = Math.hypot(dx, dz) / d, far = Math.max(1 - d / MAX_DIST, 0), mid = 1 + PAN * Math.cos(az) * h, side = Math.sin(az) * h * Math.sign(dz);
  return [far * (mid - side), far * (mid + side)];
}

/** x → [鐵軌種類, 供電]。起點、終點的動力鐵軌只由按鈕供電（平常 = 煞車） */
function rails(T, tail = 60) {
  const end = Math.trunc(.4 * (T + tail)) + 3, R = new Map([[START, ['powered_rail', 'start']], [START + 1, ['rail', '']]]);
  for (let x = START + 2; x < end - 1; x++) R.set(x, ['powered_rail', (x - START) % 15 === 9 || x === end - 2 ? 'source' : 'on']);
  return R.set(end - 1, ['rail', '']).set(end, ['powered_rail', 'end']);
}

/** 每個歌曲 tick 時客戶端耳朵的 x：照遊戲的礦車物理逐 tick 算，再扣掉客戶端插值的落後 */
function earTrack(T) {
  const R = rails(T), out = new Float64Array(T); let x = START + .5, v = 0;
  for (let t = 0; t < FIRST + T; t++) {
    const [kind, power] = R.get(Math.floor(x)), on = kind === 'powered_rail' && (power === 'on' || power === 'source' || power === 'start' && t >= LAUNCH && t < LAUNCH + 20);
    if (kind === 'powered_rail' && !on) v = v < .03 ? 0 : v * .5;
    x += Math.min(.4, .75 * v); v *= .997;
    if (on) v = v > .01 ? v + .06 : .02;
    if (t >= FIRST) out[t - FIRST] = x - LAG;
  }
  return out;
}

/** 每個 tick 的候選格，由大聲到小聲：slots[t] = { n, pos: [x,y,z,節]…, g: 兩耳平均, lr: [左,右]…, sand, dead } */
class Hall {
  constructor(T) {
    this.T = T; this.ear = earTrack(T);
    this.slots = Array.from({ length: T }, (_, t) => {
      const p = t % 2, s = [];
      SEGS[p].forEach(([a, b], seg) => {
        if ((t >> 1) < seg) return;
        const [x0, q] = cell((t >> 1) - seg), y = ROW_Y[p][q], row = y / 3;
        for (let z = a; z <= b; z++) for (const sg of [-1, 1]) for (const dx of [-1, 1]) {
          const x = x0 + dx + .5 - this.ear[t], [l, r] = hear(x, y + .5 - EYE, sg * z);
          if (Math.sqrt((x - LAG) ** 2 + (y + .5 - FEET) ** 2 + z * z) >= MAX_DIST - .5 || l + r <= .02) continue;   // 伺服器用腳的位置判斷 48 格
          // 沙子需要正下方一格玻璃支撐；上一列若在同一處放沙子，這一格就要空著
          const sand = dx > 0 && SAND[row % 2].includes(z), dead = dx > 0 && row < 7 && SAND[(row + 1) % 2].includes(z);
          s.push({ x: x0 + dx, y, z: sg * z, seg, l, r, g: (l + r) / 2, kind: dead ? 2 : sand ? 1 : 0 });
        }
      });
      return s.sort((a, b) => b.g - a.g);
    });
  }
}

const BLOCK = { harp2: FLOOR, bassattack: 'oak_planks', bd: 'stone', snare: 'sand', hat: 'glass', guitar: 'white_wool', flute: 'clay', bell: 'gold_block', icechime: 'packed_ice',
  xylobone: 'bone_block', iron_xylophone: 'iron_block', cow_bell: 'soul_sand', didgeridoo: 'pumpkin', bit: 'emerald_block', banjo: 'hay_block', pling: 'glowstone',
  trumpet: 'waxed_copper_block', trumpet_exposed: 'waxed_exposed_copper', trumpet_weathered: 'waxed_weathered_copper', trumpet_oxidized: 'waxed_oxidized_copper' };
const NAME = { harp2: 'harp', bassattack: 'bass', bd: 'basedrum', icechime: 'chime', xylobone: 'xylophone' };      // 音檔 → 方塊狀態裡的樂器名
const FACE = { '1,0': 'west', '-1,0': 'east', '0,1': 'north', '0,-1': 'south' };                                  // 訊號前進方向 → 中繼器 facing（輸入端）

/** 電路所在的長方體：每格存調色盤編號（0 = 空氣） */
class Grid {
  constructor(T) { Object.assign(this, { x0: -48, y0: -4, z0: -56, nx: Math.ceil((.4 * T + 176) / 16) * 16, ny: 32, nz: 112, names: ['air'], id: new Map([['air', 0]]) }); this.v = new Uint16Array(this.nx * this.ny * this.nz); }
  at(x, y, z) { return ((x - this.x0) * this.nz + z - this.z0) * this.ny + y - this.y0; }
  has(x, y, z) { return x >= this.x0 && x < this.x0 + this.nx && y >= this.y0 && y < this.y0 + this.ny && z >= this.z0 && z < this.z0 + this.nz; }
  get(x, y, z) { return this.has(x, y, z) ? this.names[this.v[this.at(x, y, z)]] : 'air'; }
  put(x, y, z, b) {
    if (!this.has(x, y, z)) throw new Error(`超出範圍 ${x},${y},${z}`);
    let k = this.id.get(b); if (k === undefined) { this.id.set(b, k = this.names.length); this.names.push(b); }
    const i = this.at(x, y, z); if (this.v[i] && this.v[i] !== k) throw new Error(`方塊衝突 ${x},${y},${z}：${this.names[this.v[i]]} / ${b}`); this.v[i] = k;
  }
}

/** 音符 [{tick,x,y,z,seg,instrument,note}] → Grid：音符、12 條主幹、肋骨、鐵軌、車站、點火電路 */
function circuit(notes, T) {
  const B = new Grid(T), far = new Map(), put = (x, y, z, b) => B.put(x, y, z, b);
  const dust = (x, y, z, base = BASE) => { put(x, y - 1, z, base); put(x, y, z, 'redstone_wire'); };
  const rep = (x, y, z, way, delay = 1, base = BASE) => { put(x, y - 1, z, base); put(x, y, z, `repeater[delay=${delay},facing=${FACE[way]}]`); };
  let last = 0;
  for (const n of notes) {
    const x0 = cell((n.tick >> 1) - n.seg)[0], k = `${x0},${n.y},${Math.sign(n.z)}`, b = BLOCK[n.instrument];
    far.set(k, Math.max(far.get(k) ?? 0, Math.abs(n.z))); last = Math.max(last, x0 / 3);
    if (b === 'sand') put(n.x, n.y - 2, n.z, 'glass');
    put(n.x, n.y - 1, n.z, b); put(n.x, n.y, n.z, `note_block[instrument=${NAME[n.instrument] ?? n.instrument},note=${n.note}]`);
  }
  for (const p of [0, 1]) for (const [q, y] of ROW_Y[p].entries()) for (const zt of p ? [-ZT, ZT] : [0]) {
    const h = y + 1;
    rep(-2, h, zt, [1, 0], q + 1, TRUNK); dust(-1, h, zt, TRUNK);
    for (let c = 0; c <= last; c++) {
      const x0 = 3 * c;
      dust(x0, h, zt, TRUNK);
      if (c < last) { rep(x0 + 1, h, zt, [1, 0], ROWS[c % 4], TRUNK); dust(x0 + 2, h, zt, TRUNK); }
      for (const s of p ? [Math.sign(zt)] : [-1, 1]) for (let z = Math.abs(zt) + 1; z <= (far.get(`${x0},${y},${s}`) ?? 0); z++)
        z === SEGS[p][1][0] - 1 || z === SEGS[p][2][0] - 1 ? rep(x0, h, z * s, [0, s], 1, BASE) : dust(x0, h, z * s, BASE);
    }
  }
  station(put, dust, rep);
  const R = rails(T), end = Math.max(...R.keys()) + 1;
  for (const [x, [kind, power]] of R) { put(x, RAIL_Y - 1, 0, power === 'source' ? 'redstone_block' : BASE); put(x, RAIL_Y, 0, `${kind}[powered=${power === 'on' || power === 'source'}]`); }
  put(end, RAIL_Y, 0, 'gold_block'); put(end, RAIL_Y + 1, 0, 'stone_button[face=floor,facing=north]');
  for (let x = START - 4; x < START + 4; x++) for (let z = -5; z < 4; z++) if (z < 0 || x < START - (z ? 0 : 1)) put(x, RAIL_Y - 1, z, BASE);      // 上車平台
  return B;
}

/** 起點：右前方柱子上的按鈕 → 起點鐵軌、延遲線 → 點火 → 三座螺旋梯 → 12 條主幹 */
function station(put, dust, rep) {
  const y = RAIL_Y, X = START, h = y - 3;
  put(X - 1, y, 0, 'gold_block'); put(X - 1, y - 1, 0, BASE);                                  // 靠背：鐵軌供電時把車往 +x 推
  put(X + 3, y + 1, 1, 'gold_block'); put(X + 2, y + 1, 1, 'stone_button[face=wall,facing=west]');
  dust(X + 3, y, 1); for (let x = X; x < X + 4; x++) dust(x, y, 2);
  rep(X, y, 1, [0, -1], LAUNCH / 2);
  [4, 5, 6].forEach((d, i) => dust(X + d, y - 1 - i, 2));
  dust(X + 6, h, 1); dust(X + 6, h, 0); REPS.forEach((d, i) => rep(X + 7 + i, h, 0, [1, 0], d));
  // 點火：中央 8 gt、兩側 9 gt。兩顆黏性活塞接力推紅石塊，剛好差 1 gt（中繼器只能做出偶數 gt）
  for (let z = -4; z < 5; z++) dust(XS, h, z);
  for (let i = 1; i < 8; i++) dust(XS + i, h, 0);
  for (const z of [-4, 4]) {
    rep(XS + 1, h, z, [1, 0]);
    for (const [o, b] of [[2, 'sticky_piston[facing=east]'], [3, 'redstone_block'], [5, 'sticky_piston[facing=east]'], [6, 'redstone_block']]) { put(XS + o, h, z, b); put(XS + o, h - 1, z, BASE); }
  }
  for (const [z, k] of [[-4, 1], [0, 4], [4, 1]]) { rep(XS + 8, h, z, [1, 0], k); dust(XS + 9, h, z); rep(XS + 10, h, z, [1, 0]); dust(XS + 11, h, z); }
  rep(-5, h, 0, [1, 0]);
  for (const s of [-1, 1]) { dust(XS + 11, h + 1, 5 * s); dust(XS + 11, h + 2, 6 * s); dust(-5, y, ZT * s); rep(-4, y, ZT * s, [1, 0]); }
  for (const [z0, z1, hs] of [[0, 1, [1, 4, 7, 10]], [-ZT, -ZT - 1, [13, 16, 19, 22]], [ZT, ZT + 1, [13, 16, 19, 22]]])
    hs.forEach((k, i) => { dust(-3, k, z0); if (i < 3) { dust(-3, k + 1, z1); dust(-4, k + 2, z1); dust(-4, k + 3, z0); } });
}
Object.assign(globalThis, { Hall, Grid, hear, earTrack, rails, circuit, cell, RAIL_Y, START, EYE, NAME, BLOCK });
