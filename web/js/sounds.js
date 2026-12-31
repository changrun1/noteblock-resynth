'use strict';
// 音符盒音色：使用者自己的 .minecraft 裡的官方音檔（依雜湊辨認，不隨程式散布）→ 每個音高在遊戲裡實際的波形
const VERSIONS = {
  '26.2': { data: 4903, sounds: { banjo: '6a859c09d4960d1122947be21504ebcc7f37a8a4', bassattack: '4211ca09a11fcf0bb2f20d210389ddeae6e0fc8e', bd: '11fb23958cae11865bedec00522d70a188ca5d1b', bell: 'a1e833dec61595dc79d0c672fcd7838579ca4b14', bit: '496a1bcb51a8a67b628d0d444fbac88994a4b231', cow_bell: 'd6d79daa625442e143f9b2b9157e3d8af2800094', didgeridoo: 'ed0556eeed6f8f8c48b06a34401592215fe80f60', flute: '0445f088325b39038df2b37a958ec6c987f5e714', guitar: '4c237fdb2ea5f970c73b18dc7d17df4c5439fbed', harp2: '4a2b2aca57376ac8daf67a9c339914d2ffbe9828', hat: 'db3b85662c0000733a04d5087d7d835771a70cc5', icechime: '2368ded1c164202a059876128e68b2e70ebcdff9', iron_xylophone: 'f0c022a51c4e496fe8b57ee6a769e01e5b321e4d', pling: '774ae41e86f0b62a5cc961d1bc2e3d0aef9d229c', snare: '2db5799d39524c6f99e439d310e4a0817c61660e', xylobone: 'b97cfa83f2be06885ce9419522ad379bf96b90c7', trumpet: 'f2c01a26fb57688fc86be1c3f3953d6bfbf3bdb8', trumpet_exposed: '39a5792432cf0c1f858b118f8058194f099affbc', trumpet_weathered: '77569a04f9b225f23dbbde4fc973bdff50798f25', trumpet_oxidized: '3bbd246c8aeaabdbd50fa7d6ffbe08ec5f86fefb' } },
  '1.20.1': { data: 3465, sounds: { banjo: '3429a726bdda71c20b84d20fc35693a5eb04f096', bassattack: '037b9fb7f74381f354739d015193dc4a6897f620', bd: '1afefaa39a53606d2737bab9cb3409350cb2dc9f', bell: 'dffb5d6066ba89a4d3a609eb0c607606d4a524e2', bit: '030a7bf5b32c5b3f821adb35b7601705a45d8420', cow_bell: 'a69ab2376207659ed24a427d15997bb7fbcd5286', didgeridoo: '316d979f27d24b28a43ed4d7cfaf1e8c1f899f7b', flute: 'a7f05f19c3e553c61deb61e5e8123a82cdbec758', guitar: '3ea516355b5ec2bef08d9e6aa3ebc6626acb583b', harp2: '6b6bae253b1032ce3f3b4fb5816a9a819cac7b59', hat: 'fd2b6f745b05a2cf44a4e010f72631de2e5099f6', icechime: '562f63e81572019a66cf795cea914ed6910edb53', iron_xylophone: '10d20bc6c141437a898f73ec631e26efaf36f0b8', pling: '20d06589bd5ab81a73989bdac8ca59ecd4d66932', snare: '6967f0af60f480e81d32f1f8e5f88ccafec3a40c', xylobone: 'b7cf6b6ff19146fae41a39025ab709ea90bcc439' } },
};

/** Ogg Vorbis 識別標頭裡的取樣率 */
const oggRate = u8 => { for (let i = 0; i < 200; i++) if (u8[i] === 1 && String.fromCharCode(...u8.subarray(i + 1, i + 7)) === 'vorbis') return new DataView(u8.buffer, u8.byteOffset).getUint32(i + 12, true); throw new Error('不是 Ogg Vorbis'); };

/** raw：{ 樂器: { y: 波形, rate } } → 音色庫。變調照遊戲的 OpenAL：以 44.1 kHz 混音、線性內插 */
async function makeBank(raw) {
  const bank = [];
  for (const [instrument, { y, rate }] of Object.entries(raw)) for (let note = 0; note < 25; note++) {
    const step = Math.round(rate * 2 ** ((note - 12) / 12) / SR * 4096) / 4096, n = Math.ceil(y.length / step), x = new Float32Array(n + 64);      // OpenAL 的步進是 1/4096 定點
    for (let i = 0; i < n; i++) { const p = i * step, a = Math.floor(p); x[i] = y[a] + ((y[a + 1] ?? 0) - y[a]) * (p - a); }
    bank.push({ instrument, note, wave: resample(x, SR, FS), ticks: Math.ceil(y.length / (rate * 2 ** ((note - 12) / 12)) * 20 - 1e-6), k: bank.length });
    await breathe();
  }
  return bank.sort((p, q) => q.wave.length - p.wave.length || p.k - q.k);
}
Object.assign(globalThis, { VERSIONS, oggRate, makeBank });
