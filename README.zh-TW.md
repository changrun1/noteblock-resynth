# noteblock-resynth

[English](README.md) · 繁體中文

**不用模組、不用資源包：把任何歌（含人聲與歌詞）轉成 Minecraft Java 1.20.1 裡真的由紅石觸發的音符盒電路。**

*Resynthesize any audio track — including singing vocals & Mandarin speech — into a playable vanilla Minecraft 1.20.1 redstone note-block contraption. No mods, no resource packs, no MIDI transcription.*

---

## Demo（純原版 1.20.1 實錄）

https://github.com/user-attachments/assets/b58d5718-343c-4a78-b126-87d6ae6454d4

**[Let It Go 完整實機錄影（3:49，MP4）](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/Let-It-Go-full-gameplay.mp4)** · [短版精華（MP4）](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/Let-It-Go-moving-highlight-clean.mp4) · [播放前僅啟用原版資料包的畫面](docs/vanilla-only.png)

新版預覽採用實驗性的主旋律優先擬合，沿用 v2.0 移動聆聽的紅石藍圖。建造資料包已停用；指令方塊負責啟動和移動玩家，所有音訊由實際音階盒播放。下方下載仍為 v2.0 發行版。

- 🔊 **[原始高畫質有聲實錄（MP4，37 秒）](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/demo_little_happiness.mp4)** — 無資源包、無模組，連右下角原版無障礙字幕「播放音階盒」都在即時跳動。
- 📦 **[直接下載《小幸運》Datapack（免裝 Python，直接丟進 1.20.1 存檔 `datapacks/`）](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/little_happiness_music_pack.zip)** — 65,019 顆音符盒、長 7,796 格、支援播完一鍵重播。

---

## 這和一般的 MIDI 轉音符盒哪裡不一樣？

傳統工具（如 Note Block Studio）是把樂譜／MIDI 對應到音高，播不出人聲與歌詞。這個專案把音符盒當成**聲學合成器**：

- **頻譜層逼近，而非 MIDI 轉譜**：直接拿遊戲 16 種音符盒 `.ogg` 原檔（照 OpenAL `AL_PITCH` 重取樣變調）當固定字典，做**功率域稀疏卷積 NMF**，每 game tick（50 ms）以最多 52 顆音符盒疊加逼近人聲共振峰與伴奏；並用 pYIN 抽出主旋律交給 `harp` 強化辨識度。
- **把真實遊戲引擎限制寫進求解器**：納入 247 個 OpenAL 靜態聲道上限（每個音會佔住聲道直到音檔播完）、音符盒 48 格線性距離衰減、同音疊加上限，以及沙子（`snare`）掉落所需的玻璃支撐與層間避讓。
- **真的開無頭 1.20.1 伺服器逐顆驗證**：透過 [tools/redstone_test.py](tools/redstone_test.py) 自動起伺服器建圖並探針記錄每個音符盒的觸發 `gametime`，確保 616 / 616 顆音符盒在首播與一鍵重播都精準落在 `按下 + 1 + 歌曲 tick`。

```mermaid
flowchart LR
    A["音檔 (.mp4/.mp3/.wav)"] --> B["Demucs 人聲分離"]
    B --> C["pYIN 主旋律 (harp)"]
    B --> D["稀疏卷積 NMF (16×25 遊戲音色字典)"]
    C --> E["名額與 247 聲道分配器"]
    D --> E
    E --> F["v2 雙層紅石佈局 (52 格/tick)"]
    F --> G["Datapack (分區建造 + 一鍵重播)"]
    F --> H["遊戲內物理模擬 (A/B 對比音檔)"]
```

---

## 快速開始（Quick Start）

### 1. 環境安裝

需要 Python 3.10+、ffmpeg（讀取 `.mp4`/`.mp3` 用）與本機安裝的 Minecraft Java 版（會自動從 `.minecraft/assets` 讀取 16 個音符盒 `.ogg`，不需要手動解包；若要手動指定目錄，可設環境變數 `MINECRAFT_DIR` 或放到 `minecraft/sounds/note/*.ogg`）。

```bash
pip install -r requirements.txt
```

### 2. 產生紅石 Datapack

把音樂檔（支援 `.mp4` / `.mp3` / `.wav` / `.flac` / `.m4a` / `.ogg`）放進 `music/`，或直接給音檔路徑：

```bash
# 有人聲的歌（預設：harp 主旋律 → 人聲 NMF → 伴奏 NMF × 0.7）
python -m noteblock.make_song --song 小幸運

# 純樂器（跳過 Demucs，直接整首做 NMF）
python -m noteblock.make_song --song Summer --instrumental

# 順便安裝進指定 Minecraft 存檔（舊的 music_pack 會先備份）
python -m noteblock.make_song --song 小幸運 --install 新的世界3
```

輸出位置：
- `output/datapack_v2_<歌名>/music_pack/`：可直接放進世界 `datapacks/` 的資料包
- `output/compare/v2電路/`：原曲、遊戲內物理模擬音檔、以及三段 A/B 對比音檔

### 3. 進遊戲建造與播放（Minecraft Java 1.20.1）

1. `/reload`（首次放入請執行 `/datapack enable "file/music_pack"`）
2. 飛到空曠處執行 `/function music:play`（建議先 `/weather clear`）
3. 等待約 30 秒分區建造完成，出現「建造完成！」後按下起點旁的石頭按鈕
4. 玩家會自動騎上隱形盔甲座沿波前移動（視角自由），播完自動傳回起點按鈕旁，**可直接原地再按重播**

> **音量提醒**：每 tick 同時觸發數十顆音符盒，遊戲音量 100% 時會嚴重削波破音。建議把「主音量 × 唱片機／音符盒」調到約 **10%**。

---

## v2 紅石電路設計

- **雙層獨立中繼器線**：上層（`y=3`）負責偶數 tick、下層（`y=0`）負責奇數 tick；啟動時由兩個指令方塊精準錯開 1 game tick。
- **波前速度**：每段長 3 格、每 2 gt 走一段（1.5 格/tick）；每段紅石粉向 `z` 兩側延伸各 13 格，每層每段 52 顆音符盒。
- **一鍵重播脈衝**：啟動紅石塊維持 3–4 gt 後由指令方塊鏈自動復位，下降緣緊跟波前把整條 6000+ 格電路清回低電位，不需要重建即可重播。
- **分區強制載入**：建造時一次只 `forceload` 約 510 格（≤100 區塊），建完即解除；播放時只保留起點控制台 4 個區塊，其餘由跟隨鏡頭移動的玩家動態載入。
- **沙子支撐避讓**：偶數層 `snare` 底下自動放玻璃支撐，並在分配時避開奇數層同一格。

---

## 驗證紀錄（`tools/redstone_test.py`）

- **v2 電路首播與重播**：在真實無頭 1.20.1 伺服器上，616 顆測試音符盒在首播與未重建直接重播時，**全部 616 / 616 顆精準於 `按下 + 1 + 歌曲 tick` 觸發**，樂器、音高、上方空氣與沙子支撐 0 錯誤。
- **抓出舊版硬體 Bug**：同一套探針測出舊版（`legacy/`）用活塞推紅石塊的奇數層實際延遲是 2 gt 而非設計的 3 gt，導致奇數層全部早 1 tick。
- **長曲分區建造**：整首歌（6000+ 格）分區建造約 30 秒完成，遠端抽樣方塊全數正確，結束後只剩控制台 4 區塊被強制載入。

---

## 實驗結論（耳朵說了算）

`experiments/` 保留了整個研究過程的腳本（部分舊路徑僅作紀錄）：

- **人聲與說話可懂度**：人聲優化版（`harp` 主旋律＋人聲 NMF＋伴奏）綜合聽感最好；針對未聽過的中文句子做盲測，純音符盒說話約有 **85–90%** 可懂度。
- **子音是物理極限**：Minecraft 1 tick = 50 ms，比子音瞬態粗太多，單獨加子音噪音層沒有幫助。
- **額外紅石音效無效**：實測把生物頭、門、活塞、鐘等紅石可觸發音效加進 NMF 字典，結果**對照組的白噪音分數一樣好**，沒有證據能提升還原度，故不納入正式流程。
- **指標僅供參考**：chroma、Mel 相似度適合比較不同音符盒版本之間的差異，不能取代實際用耳朵聽。

---

## 專案結構

| 路徑 | 說明 |
|---|---|
| `noteblock/separate.py` | 音檔讀取與 Demucs 人聲／伴奏分離（自動使用 CUDA／CPU） |
| `noteblock/game.py` | 自動從本地或 `.minecraft/assets` 載入音符盒原檔並依 `AL_PITCH` 變調 |
| `noteblock/solver.py` | 功率域稀疏卷積 NMF、pYIN 主旋律與 247 聲道／52 格分配器 |
| `noteblock/layout.py` | v2 雙層紅石座標配置、分區建造與一鍵重播 datapack 產生器 |
| `noteblock/simulate.py` | 依實際方塊座標、鏡頭軌跡、距離衰減與聲道上限渲染遊戲內模擬音訊 |
| `noteblock/make_song.py` | 一鍵 CLI 入口（分離 → 求解 → datapack → 模擬 → 安裝進世界） |
| `tools/redstone_test.py` | 無頭 1.20.1 伺服器自動化時序、重播與分區建造驗證工具 |
| `experiments/` | 實驗紀錄（母音、子音、中文說話盲測、額外音效對照組等） |
| `legacy/` | 第一版原型（逐幀 NNLS、v1 活塞紅石電路） |

---

## License

[MIT](LICENSE)
