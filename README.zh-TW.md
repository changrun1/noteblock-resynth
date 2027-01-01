# noteblock-resynth

[English](README.md) · 繁體中文

**不用模組、不用資源包：把任何歌（含人聲與歌詞）轉成 Minecraft Java 1.20.1 裡真的由紅石觸發的音符盒電路。**

*Resynthesize any audio track — including singing vocals & Mandarin speech — into a playable vanilla Minecraft 1.20.1 redstone note-block contraption. No mods, no resource packs, no MIDI transcription.*

**[開啟網頁轉換器 →](https://changrun1.github.io/noteblock-resynth/zh-TW.html)** · [English](https://changrun1.github.io/noteblock-resynth/)

---

## Demo：WebGPU 新版擬合（Minecraft Java 26.2 實錄）

[![播放 30 秒實機展示](web/demo/Let-It-Go-preview.jpg)](https://changrun1.github.io/noteblock-resynth/demo/Let-It-Go-26.2-WebGPU-chorus.mp4)

**[▶ 播放 30 秒有聲實機展示](https://changrun1.github.io/noteblock-resynth/demo/Let-It-Go-26.2-WebGPU-chorus.mp4)**

**Let It Go 副歌精華。** 由網頁 WebGPU 轉換器產出的紅石世界，畫面與音符盒音訊均是原版 Minecraft 的實際錄製，未混入原曲或模擬音軌。礦車沿著紅石聲場移動，播放時不需要指令、指令方塊、資料包、模組或資源包。影片仍採用先前的冰雪外觀，目前轉換器已改為木板及草地。

[先前 Minecraft 1.20.1 v3 礦車展示](https://github.com/user-attachments/assets/13851969-b975-49fd-bd2e-362fb5bf3515)

- [先前 v2.0 完整實錄（MP4）](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/Let-It-Go-full-gameplay.mp4)
- [原始《小幸運》高畫質有聲實錄（MP4）](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/demo_little_happiness.mp4)
- [v2.0 版《小幸運》Datapack](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/little_happiness_music_pack.zip)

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

## 瀏覽器版（不用安裝 Python）

**[開啟網頁轉換器](https://changrun1.github.io/noteblock-resynth/zh-TW.html)**。使用支援 WebGPU 的桌面版 Chrome 或 Edge；不必安裝 Python、架設伺服器或自行建置本專案。

1. 選擇 Minecraft Java 版本（26.2 或 1.20.1）。先用官方啟動器安裝並開啟該版本一次，再選擇遊戲的 `assets/objects` 資料夾（Windows：`%APPDATA%/.minecraft/assets/objects`；macOS：`~/Library/Application Support/minecraft/assets/objects`；Linux：`~/.minecraft/assets/objects`）。網頁只讀取並快取所需音色。
2. 選擇音檔、選擇音檔內容、開始轉換。有人聲的歌曲首次需下載約 67 MB 的 UVR Kim_Vocal_2 模型及 ONNX 執行庫；純音樂與自備分軌模式不需要該模型。音訊與音色在瀏覽器本機處理，不會上傳；下載模型及執行庫需網路。
3. 試聽模擬結果、下載世界 ZIP，將解壓縮的世界資料夾放進遊戲的 `saves`，使用對應 Java 版本開啟。依網頁建議調低唱片機／音階盒音量，上礦車並按開始按鈕。

試用建議先選短片段，裁切後最長 10 分鐘。速度視 GPU 而定；本專案不重新散布 Minecraft 遊戲音色。

開發者可查看 `web/` 靜態網頁；`tests/web_world_server.py` 能把測試世界放進官方伺服器，逐顆核對音符盒的觸發時間。

## v3 新版礦車流程（Minecraft Java 版本選擇）

新版可選擇已安裝的 Minecraft Java 版本：1.20.1 使用原本 16 種音色（400 種音符聲音），26.1 以上若有四種銅塊小號音色，則使用 20 種（500 種音符聲音）。採用上蠟銅塊防止氧化改變音色。最新版求解器保留旋律優先，量化多餘聲音與持續音調變失配，讓樂器依代價競爭，不硬性禁用小號，也不需要 Whisper。音色來自本機遊戲資源，不隨程式散布。

```bash
pip install -r requirements.txt
python tools/cart_make.py prep output/my-song --song "my-song.mp3" --version 26.2
python tools/cart_make.py solve output/my-song --workers 2 --threads 2
python tools/cart_make.py merge output/my-song
python tools/cart_make.py render output/my-song
python tools/cart_check.py output/my-song
```

已有分離音軌可用 `--stems` 指定含 vocals.wav、background.wav 的資料夾。模擬結果在 `preview.wav`。同一輸出資料夾可續跑，但換 Minecraft 版本請使用新資料夾。

下載完全相同版本的官方 server.jar，確認符合 [Minecraft EULA](https://www.minecraft.net/eula)，並指定對應 Java（1.20.1 要 Java 17、26.2 要 Java 25）：

```bash
python tools/cart_build.py output/my-song --server-jar /path/to/server.jar --java /path/to/java
```

將生成的 `output/my-song/world` 放入遊戲 saves 資料夾。建造器會實際檢查方塊、移除臨時建造資料包。坐上礦車，面向 +X 前方按開始按鈕即可純紅石播放。新版已用 26.2 驗證音色與方塊，其他版本及新版整首實機播放仍需進一步驗證。下方原本 v2.0 流程仍保留。

## 快速開始（v2.0）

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
