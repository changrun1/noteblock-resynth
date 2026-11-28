# 歌曲 → 紅石音符盒

把一首歌（含人聲）轉成 Minecraft Java 1.20.1 裡**真的由紅石觸發的音符盒**，產生 datapack：在遊戲裡執行一次就會蓋出整首歌的電路，按下按鈕後玩家被一路載著聽完。

## 用法

```
python -m noteblock.make_song --song 小幸運                       # 有人聲的歌
python -m noteblock.make_song --song Summer --instrumental        # 純樂器
python -m noteblock.make_song --song 小幸運 --install 新的世界3     # 順便裝進世界（舊的會備份）
```

需要：`music/<歌名>.mp4`、從遊戲 assets 解出的 `minecraft/sounds/note/*.ogg`、Python 套件 librosa / numpy / scipy / soundfile / torch / demucs。

遊戲裡：`/reload` →（剛放進去的 datapack 要 `/datapack enable "file/music_pack"`）→ 在空地執行 `/function music:play` → 出現「建造完成」後按起點旁的按鈕。

## 流程

| 步驟 | 模組 | 做什麼 |
|---|---|---|
| 分離 | `noteblock/separate.py` | Demucs 拆成人聲／伴奏（快取在 `output/separated/`） |
| 求解 | `noteblock/solver.py` | 以 16 種音色 × 25 音高的遊戲音色當字典，做稀疏卷積 NMF；人聲旋律用 pYIN 交給 harp；再依「旋律 → 人聲 → 伴奏」把強度量化成整數次數 |
| 佈局 | `noteblock/layout.py` | 把每個音放到實際的方塊位置，產生 datapack（建造、強制載入、指令方塊控制台） |
| 模擬 | `noteblock/simulate.py` | 依方塊位置、鏡頭路徑、距離衰減、聲道上限渲染成音訊，做對比音檔 |
| 驗證 | `tools/redstone_test.py` | 在無頭 1.20.1 伺服器上蓋測試結構，逐 tick 記錄每個音符盒的觸發時間 |

## 電路（v2）

- 兩層獨立的中繼器線：上層負責偶數 tick、下層負責奇數 tick。啟動時用兩個指令方塊錯開 1 tick（指令方塊被觸發後固定隔 1 tick 執行）。
- 每段 3 格、每 2 tick 走一段（波前每 tick 前進 1.5 格）；每段的紅石粉往 z 兩側各 13 格，每層每段 52 個音符盒。
- 沙子（snare）底下放玻璃支撐，並避開奇數層同一格。
- 建造時分區強制載入（一次約 510 格），蓋完就解除；播放時只保留控制台 4 個區塊。
- 鏡頭：玩家騎在隱形盔甲座上（視角自由），重複型指令方塊每 tick 推 1.5 格，走滿 tick 數自動結束。

## 遊戲限制（求解時都有算進去）

- 每 tick 最多 52 個音符盒；同一個音最多疊 5 個（疊加 = 變大聲）。
- 同時發聲最多 247 個（OpenAL 音源池），每個音佔聲道直到音檔播完。
- 音符盒音量 3.0 → 48 格內線性衰減；變調是重取樣（音高越高越短）。
- 加總音量很大：遊戲音量 100% 時會破音，需要時把「主音量 × 唱片機/音符盒」調到約 10%。

## 驗證過的事（tools/redstone_test.py）

- v2：616 個音符盒全部在「按下後 1 tick + 歌曲 tick」觸發，樂器、音高、上方空氣、沙子都正確。
- 舊版（`legacy/`）的奇數 tick 靠活塞，實際延遲 2 tick 而非設計的 3 tick，奇數層每個音都早 1 tick。
- 整首歌（6000+ 格）分區建造約 30 秒完成，抽樣的遠端方塊正確，建完只剩控制台被強制載入。

## 資料夾

- `noteblock/`：正式流程
- `tools/`：伺服器驗證
- `experiments/`：研究紀錄（母音、子音、說話盲測、額外音效、人聲優化等），保留原樣，部分腳本的路徑已經過時
- `legacy/`：一年前的第一版（逐幀 NNLS、v1 電路）
- `output/`、`music/`、`minecraft/`：不進版控

## 研究結論（耳朵說了算）

- 人聲優化版（harp 主旋律＋人聲 NMF＋伴奏）綜合最好；說話的盲測，沒聽過的句子大約聽得懂 85–90%。
- 子音做不出來：遊戲 tick 是 50 ms，比子音粗太多。
- 生物頭、門、活塞等額外音效：沒有證據有幫助（對照組的白噪音分數一樣好）。
- 指標（chroma、Mel 相似度）只適合比較音符盒版本之間的差異，不能取代聽。
