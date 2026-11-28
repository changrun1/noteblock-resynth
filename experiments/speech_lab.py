"""用 Whisper 當「聽眾」篩選音符盒說話的處理方法，再產生給人耳的盲測。

評分：Whisper(small) 轉寫 → pypinyin 無聲調音節 → 與原句的音節編輯距離 → 音節正確率。
所有版本都是 A 流程（功率域稀疏卷積 NMF、遊戲音色、整數疊加 ≤5、每 tick 14/15 個），
差別只在 NMF 之前對聲音做的前處理與參數。
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import ceiling
import lyrics_lab as ll
import mc_sim
import vocal_opt as vo
from mc_sim import SR, Samples

OUT = mc_sim.ROOT / "output" / "analysis" / "speech"
DEV = ["今天下午的會議改到三點半", "請把窗戶旁邊的那盆花搬到陽台", "火車因為大雨延誤了四十分鐘",
       "我昨天在夜市買了一雙藍色的鞋子", "這座橋是在一百年前蓋好的", "小狗跑進廚房偷吃了半條魚",
       "他打算明年冬天去北海道滑雪", "圖書館星期一不開放"]


def tts(text, path):
    ps = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.SelectVoice('Microsoft Hanhan Desktop'); $s.Rate=-1; "
          f"$s.SetOutputToWaveFile('{path}'); $s.Speak('{text}'); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def compress(y, ratio=2.0, win=0.02):
    """快速響度壓縮：小聲的音節拉大，讓它們也分得到名額。"""
    n = int(win * SR)
    env = np.sqrt(np.convolve(y ** 2, np.ones(n) / n, mode="same")) + 1e-6
    ref = np.percentile(env, 95)
    g = np.clip((env / ref) ** (1 / ratio - 1), 0.5, 8.0)
    g = np.convolve(g, np.ones(n) / n, mode="same")
    return (y * g).astype(np.float32)


def preemph(y, a=0.7):
    return np.append(y[0], y[1:] - a * y[:-1]).astype(np.float32)


VARIANTS = {
    "A": dict(),
    "A_壓縮": dict(comp=True),
    "A_預強調": dict(pre=True),
    "A_壓縮+預強調": dict(comp=True, pre=True),
    "A_稀疏0.1": dict(l1=0.1),
    "A_稀疏0.6": dict(l1=0.6),
    "A_scale95": dict(pct=95),
    "A_壓縮3+預強調0.7": dict(comp=True, pre=True, ratio=3.0),
    "A_壓縮2+預強調0.9": dict(comp=True, pre=True, pa=0.9),
    "A_壓縮3+預強調0.9": dict(comp=True, pre=True, ratio=3.0, pa=0.9),
    "A_壓縮4+預強調0.95": dict(comp=True, pre=True, ratio=4.0, pa=0.95),
}


def render_A(audio, labels, W, game, comp=False, pre=False, l1=0.3, pct=99, ratio=2.0, pa=0.7):
    x = audio
    if comp:
        x = compress(x, ratio=ratio)
    if pre:
        x = preemph(x, a=pa)
    G = np.sqrt(ceiling.conv_nmf(ceiling.mel(np.concatenate([x, np.zeros(4096)])), W, iters=150, l1=l1))
    G = vo.scale_to_hits(G, pct)
    Q = vo.alloc([G], G.shape[1])[0]
    return ll.render_cmds(Q, labels, game, len(audio))


_model = None


def asr(y):
    global _model
    import whisper
    if _model is None:
        _model = whisper.load_model("small")
    y16 = librosa.resample(np.asarray(y, np.float32), orig_sr=SR, target_sr=16000)
    r = _model.transcribe(y16, language="zh", temperature=0, fp16=False, condition_on_previous_text=False)
    return r["text"].strip()


def syllables(text):
    from pypinyin import lazy_pinyin
    return [s for s in lazy_pinyin([c for c in text if "一" <= c <= "鿿"])]


def syl_acc(ref, hyp):
    a, b = syllables(ref), syllables(hyp)
    d = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(b) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
    return max(0.0, 1 - d[len(b)] / max(len(a), 1))


def load_sentence(text, d, i):
    p = d / f"{i:02d}_tts.wav"
    if not p.exists():
        tts(text, str(p))
    y, _ = librosa.load(p, sr=SR)
    return np.concatenate([np.zeros(int(0.2 * SR), np.float32), y, np.zeros(int(0.4 * SR), np.float32)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="dev", choices=["dev", "blind"])
    ap.add_argument("--best", default="A")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    game = Samples("game")
    labels, W = ceiling.build_templates(game)

    if a.stage == "dev":
        d = OUT / "dev"
        d.mkdir(parents=True, exist_ok=True)
        run = {k: v for k, v in VARIANTS.items() if not a.only or k in a.only.split(",")}
        scores = {"原聲TTS": []} | {k: [] for k in run}
        for i, text in enumerate(DEV):
            y = load_sentence(text, d, i)
            h = asr(y)
            scores["原聲TTS"].append(syl_acc(text, h))
            for k, kw in run.items():
                r = render_A(y, labels, W, game, **kw)
                sf.write(d / f"{i:02d}_{k}.wav", ll.loud(r), SR)
                h = asr(r)
                scores[k].append(syl_acc(text, h))
                print(f"{i} {k:12s} {scores[k][-1]:.2f}  {h}", flush=True)
        summary = {k: round(float(np.mean(v)), 3) for k, v in scores.items()}
        json.dump({"summary": summary, "per_sentence": scores}, open(d / f"whisper_scores{'_' + str(len(run)) if a.only else ''}.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("\nWhisper 音節正確率：", summary)
        return

    # 盲測：句子不印出，只寫進答案檔
    d = OUT / "盲測"
    d.mkdir(parents=True, exist_ok=True)
    work = OUT / "blind_work"
    work.mkdir(exist_ok=True)
    texts = json.load(open(Path(__file__).with_name("blind_sentences.json"), encoding="utf-8"))
    rng = random.Random(11)
    methods = ["A"] * (len(texts) // 2) + [a.best] * (len(texts) - len(texts) // 2)
    rng.shuffle(methods)
    order = list(range(len(texts)))
    rng.shuffle(order)
    key = []
    for qi, ti in enumerate(order, 1):
        text, m = texts[ti], methods[qi - 1]
        y = load_sentence(text, work, ti)
        r = render_A(y, labels, W, game, **VARIANTS[m])
        sf.write(d / f"題{qi:02d}.wav", ll.loud(r), SR)
        sf.write(work / f"題{qi:02d}_原聲.wav", ll.loud(y), SR)
        key.append({"題號": qi, "答案": text, "方法": m, "whisper聽到": asr(r), "whisper音節正確率": round(syl_acc(text, asr(r)), 2)})
    json.dump(key, open(d / "答案_先別看.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"盲測 {len(texts)} 題已產生")


if __name__ == "__main__":
    main()
