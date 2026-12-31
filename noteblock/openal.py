"""用遊戲自己的 OpenAL Soft（LWJGL 3.3.1 附的 DLL）離線渲染：變調的重取樣器、聲像、距離衰減都和 1.20.1 客戶端相同，不必開遊戲。"""
import ctypes as C
import os
import zipfile
import hashlib
import ctypes.util
import sys

import numpy as np
import soundfile as sf

from .config import MAX_DIST, OUTPUT, SR

JAR = "libraries/org/lwjgl/lwjgl-openal/3.3.1/lwjgl-openal-3.3.1-natives-windows.jar"
CACHE = OUTPUT / "speech_redstone" / "openal"


class Mixer:
    """loopback 裝置：立體聲 float32。yaw 用遊戲角度（0 = 南 +z、90 = 西 -x、180 = 北 -z）。"""

    def __init__(self, sr=SR, yaw=180.0):
        from .game import _find_minecraft_assets
        CACHE.mkdir(parents=True, exist_ok=True)
        dll = CACHE / "OpenAL.dll"
        explicit = os.environ.get("OPENAL_LIBRARY")
        if explicit:
            library = explicit
        elif sys.platform == "win32":
            if not dll.exists():
                assets = _find_minecraft_assets()
                jars = sorted((assets.parent / "libraries/org/lwjgl/lwjgl-openal").glob("*/*natives-windows.jar")) if assets else []
                preferred = [p for p in jars if "3.3.1" in p.name]
                if not jars:
                    raise FileNotFoundError("Install Minecraft's OpenAL library or set OPENAL_LIBRARY")
                with zipfile.ZipFile((preferred or jars)[-1]) as z:
                    dll.write_bytes(z.read(next(n for n in z.namelist() if n.lower().endswith("openal.dll"))))
            library = str(dll)
        else:
            library = C.util.find_library("openal")
            if not library:
                raise RuntimeError("Install OpenAL Soft or set OPENAL_LIBRARY")
        al = self.al = C.CDLL(library)
        for f in ("alcCreateContext", "alcGetProcAddress", "alcGetString", "alGetString"):
            getattr(al, f).restype = C.c_void_p
        P = lambda name, res, *a: C.CFUNCTYPE(res, *a)(al.alcGetProcAddress(None, name))
        self.dev = P(b"alcLoopbackOpenDeviceSOFT", C.c_void_p, C.c_char_p)(None)
        self._render = P(b"alcRenderSamplesSOFT", None, C.c_void_p, C.c_void_p, C.c_int)
        at = (C.c_int * 13)(0x1990, 0x1501, 0x1991, 0x1406, 0x1007, sr, 0x1992, 0, 0x1010, 1024, 0x1011, 8, 0)
        self.ctx = al.alcCreateContext(C.c_void_p(self.dev), at)
        al.alcMakeContextCurrent(C.c_void_p(self.ctx))
        al.alEnable(0x200)  # AL_SOURCE_DISTANCE_MODEL
        self.version = C.string_at(al.alGetString(0xB002)).decode()
        r = np.radians(yaw)
        o = (C.c_float * 6)(-np.sin(r), 0, np.cos(r), 0, 1, 0)
        al.alListenerfv(0x100F, o)
        al.alListener3f(0x1004, C.c_float(0), C.c_float(0), C.c_float(0))
        self.buf = {}

    def buffer(self, path):
        if path not in self.buf:
            y, sr = sf.read(path, dtype="int16")
            assert y.ndim == 1, path
            b = C.c_uint()
            self.al.alGenBuffers(1, C.byref(b))
            self.al.alBufferData(b, 0x1101, y.ctypes.data_as(C.c_void_p), y.nbytes, sr)
            self.buf[path] = b.value
        return self.buf[path]

    def source(self, buf, pitch, pos, gain=1.0):
        al, s = self.al, C.c_uint()
        al.alGenSources(1, C.byref(s))
        assert al.alGetError() == 0
        al.alSourcei(s, 0x1009, C.c_int(buf))
        for k, v in ((0x1003, pitch), (0x100A, gain), (0x1023, MAX_DIST), (0x1021, 1.0), (0x1020, 0.0)):
            al.alSourcef(s, k, C.c_float(v))
        al.alSourcei(s, 0xD000, 0xD003)  # AL_LINEAR_DISTANCE
        al.alSource3f(s, 0x1004, *map(C.c_float, pos))
        return s

    def play(self, srcs):
        self.al.alSourcePlayv(len(srcs), (C.c_uint * len(srcs))(*[s.value for s in srcs]))

    def free(self, srcs):
        self.al.alDeleteSources(len(srcs), (C.c_uint * len(srcs))(*[s.value for s in srcs]))

    def render(self, n):
        x = np.zeros((n, 2), np.float32)
        self._render(C.c_void_p(self.dev), x.ctypes.data_as(C.c_void_p), n)
        return x


FRONT = 0.5 * 1.191  # 正前方聲源的 (L+R)/2；PAN 見 hall.py


def note_waves(labels, samples, sr=16000):
    """每個 (樂器, 音高) 在遊戲裡實際的波形（增益 1）。結果快取；沒有 DLL 的機器直接讀快取。"""
    import librosa
    from .game import pitch_rate
    CACHE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for i in dict.fromkeys(i for i, n in labels):
        digest.update(i.encode())
        digest.update(samples._sound_path(i).read_bytes())
    f = CACHE / f"bank{sr}-{digest.hexdigest()[:16]}.npz"
    if f.exists():
        z = np.load(f)
        if all(f"{i}_{n}" in z for i, n in labels):
            return [z[f"{i}_{n}"].astype(np.float32) for i, n in labels]
    m, out = Mixer(), {}
    for i, n in labels:
        s = m.source(m.buffer(str(samples._sound_path(i))), pitch_rate(n), (0, 0, -1e-4))
        m.play([s])
        x = m.render(len(samples.get(i, n)) + 64).mean(1) / FRONT
        m.free([s])
        m.render(SR // 10)
        out[f"{i}_{n}"] = librosa.resample(x, orig_sr=SR, target_sr=sr).astype(np.float16 if sr == 16000 else np.float32)
    tmp = f.with_name(f"{f.stem}-{os.getpid()}.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, f)
    return [out[f"{i}_{n}"].astype(np.float32) for i, n in labels]


def play(notes, samples, seed=0, yaw=180.0, channels=247, tail=3.0):
    """把整座大廳逐塊擺進 3D 空間播一遍（立體聲 44.1 kHz），含客戶端時序與聲道上限。回傳 (波形, 沒聲道而被丟掉的顆數)。"""
    from .game import pitch_rate
    from .hall import EYE
    from .simulate import MIX_PERIOD, client_timing
    T = max(n["tick"] for n in notes) + 1
    rng = np.random.default_rng(seed)
    start, split = client_timing(T, rng)
    due = {}
    for n in notes:
        k = int(round(start[n["tick"]] / MIX_PERIOD)) + int(rng.random() < split[n["tick"]])
        due.setdefault(k, []).append(n)
    m, step, live, out, lost = Mixer(yaw=yaw), int(round(MIX_PERIOD * SR)), [], [], 0
    k_end = int((T * 0.05 + tail) / MIX_PERIOD)
    for k in range(k_end):
        if k % 2 == 0 or k % 5 == 0:  # client tick 才回收播完的聲道
            old = [s for s, e in live if e <= k]
            if old:
                m.free(old)
            live = [q for q in live if q[1] > k]
        new = []
        for n in due.get(k, ()):
            if len(live) >= channels:
                lost += 1
                continue
            i, p = n["instrument"], n["note"]
            s = m.source(m.buffer(str(samples._sound_path(i))), pitch_rate(p), (n["x"], n["y"] + 0.5 - EYE, n["z"]))
            new.append(s)
            live.append((s, k + int(np.ceil(len(samples.get(i, p)) / step)) + 1))
        if new:
            m.play(new)
        out.append(m.render(step))
    return np.concatenate(out), lost
