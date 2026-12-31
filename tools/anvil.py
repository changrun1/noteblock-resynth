"""唯讀的最小 NBT／區域檔解析器：不經過遊戲，直接從存檔讀回每一格方塊，核對建造結果。也能改 level.dat 裡的值。"""
import gzip
import struct
import zlib
from pathlib import Path

import numpy as np

FMT = {1: ">b", 2: ">h", 3: ">i", 4: ">q", 5: ">f", 6: ">d"}


class Tag:
    """帶型別的值，寫回時才不會走樣。"""
    __slots__ = ("t", "v")

    def __init__(self, t, v):
        self.t, self.v = t, v

    def __getitem__(self, k):
        return self.v[k]

    def __contains__(self, k):
        return k in self.v


def _str(b, i):
    n = struct.unpack_from(">H", b, i)[0]
    return b[i + 2:i + 2 + n].decode("utf-8", "surrogatepass"), i + 2 + n


def _read(b, i, t):
    if t in FMT:
        n = struct.calcsize(FMT[t])
        return Tag(t, struct.unpack_from(FMT[t], b, i)[0]), i + n
    if t in (7, 11, 12):
        n, w, d = struct.unpack_from(">i", b, i)[0], {7: 1, 11: 4, 12: 8}[t], {7: ">i1", 11: ">i4", 12: ">i8"}[t]
        return Tag(t, np.frombuffer(b, d, n, i + 4)), i + 4 + n * w
    if t == 8:
        s, i = _str(b, i)
        return Tag(t, s), i
    if t == 9:
        e, n = struct.unpack_from(">bi", b, i)
        i, out = i + 5, []
        for _ in range(n):
            v, i = _read(b, i, e)
            out.append(v)
        return Tag(9, (e, out)), i
    d = {}
    while b[i]:
        e = b[i]
        k, i = _str(b, i + 1)
        d[k], i = _read(b, i, e)
    return Tag(10, d), i + 1


def loads(b):
    return _read(b, _str(b, 1)[1], b[0])[0]


def _write(x):
    s = lambda q: struct.pack(">H", len(q.encode())) + q.encode()
    if x.t in FMT:
        return struct.pack(FMT[x.t], x.v)
    if x.t in (7, 11, 12):
        return struct.pack(">i", len(x.v)) + x.v.tobytes()
    if x.t == 8:
        return s(x.v)
    if x.t == 9:
        return struct.pack(">bi", x.v[0], len(x.v[1])) + b"".join(map(_write, x.v[1]))
    return b"".join(bytes([v.t]) + s(k) + _write(v) for k, v in x.v.items()) + b"\0"


def dumps(x):
    return bytes([x.t]) + b"\0\0" + _write(x)


def level(path, edit=None):
    """讀 level.dat；給 edit(Data) 時改完寫回。"""
    root = loads(gzip.decompress(Path(path).read_bytes()))
    if edit:
        edit(root["Data"])
        Path(path).write_bytes(gzip.compress(dumps(root)))
    return root["Data"]


def chunks(region_dir):
    """逐一產生 (chunkX, chunkZ, NBT)。region 和 entities 目錄都可以。"""
    for f in sorted(Path(region_dir).glob("r.*.mca")):
        b = f.read_bytes()
        for i in range(min(1024, len(b) // 4)):
            o = struct.unpack_from(">I", b, 4 * i)[0]
            if o >> 8:
                p = (o >> 8) * 4096
                n, z = struct.unpack_from(">IB", b, p)
                raw = b[p + 5:p + 4 + n]
                c = loads({1: gzip.decompress, 2: zlib.decompress, 3: bytes}[z](raw))
                yield *((c["xPos"].v, c["zPos"].v) if "xPos" in c else map(int, c["Position"].v)), c


def blocks(chunk):
    """一個區塊 → [(sectionY, 調色盤 [(名稱, 屬性)], 索引 [y, z, x])]。"""
    out = []
    for s in chunk["sections"].v[1]:
        if "block_states" not in s:
            continue
        bs = s["block_states"]
        pal = [(p["Name"].v.removeprefix("minecraft:"), {k: v.v for k, v in p["Properties"].v.items()} if "Properties" in p else {}) for p in bs["palette"].v[1]]
        if "data" in bs:
            w = max(4, (len(pal) - 1).bit_length())
            per, d = 64 // w, bs["data"].v.astype(">u8").astype(np.uint64)
            idx = ((d[:, None] >> (np.arange(per, dtype=np.uint64) * np.uint64(w))) & np.uint64((1 << w) - 1)).reshape(-1)[:4096].astype(np.int64)
        else:
            idx = np.zeros(4096, np.int64)
        out.append((s["Y"].v, pal, idx.reshape(16, 16, 16)))
    return out
