# ASR 弱點探測工具（ASR Stress-Test Lab）

自動化聲學劣化壓力測試、崩壞點定位與跨模型基準評估框架

| 首波基準模型 | Whisper（本機推論基線） | 橫向比較模型 | Taiwan-Tongues-ASR-CE（純推論版） |
| :---- | :---- | :---- | :---- |
| 基準測試語料 | Taiwan-Tongues-ASR-CE（zhtw / 選填 hokkien） | 核心介面契約 | transcribe(audio\_path, lang) \-\> Transcription |

## 1\. 專案摘要與背景動機

ASR 弱點探測工具（ASR Stress-Test Lab）是一套專為自動語音辨識（ASR）系統設計的自動化壓力測試框架。系統透過「控制變因實驗」對標準語音施加單一或複合聲學劣化條件（背景雜訊、空間混響、語速變化、電話低音質二次壓縮、音量增益與削波破音），並同步建立純靜音與純噪音對照組，量化統計辨識錯誤率（CER / SER）變化曲線，精準定位模型在何種環境門檻下開始失效。

### 背景動機與痛點

* 模型選型缺乏台灣本土客觀基準：開發語音機器人或語音筆記應用時，團隊常依賴主觀體感或英文基準挑選模型，缺乏針對台灣繁體中文及真實生活聲學環境（如捷運車廂、吵雜咖啡廳）的系統性量化評估數據。  
* 真實環境干擾難以歸因：實際錄音往往同時混雜多種聲學劣化，當辨識失敗時，難以釐清主因是「訊噪比過低」、「說話語速過快」還是「專有名詞與同音字混淆」。

### 專案目標

* 語料規模與清洗規範：採用 Taiwan-Tongues-ASR-CE 資料集之繁體中文測試集 zhtw 作為華語核心測試集，經清洗過濾 locale=zh-cn 雜訊列並解碼為單聲道 WAV 後，自動化生成超過 10,000 筆劣化與對照測試樣本；另預留台語測試集 hokkien 作為選填擴充。  
* 分階段模型測試與比較：第一階段先以本機開源 Whisper 完成全量基準壓力測試與報告驗證；第二階段導入 Taiwan-Tongues-ASR-CE（純推論版）作為比較對象，在相同語料與劣化條件下進行橫向對比。  
* 嚴謹統計與快速上手：採用以說話者（client\_id）為單位的 Cluster Bootstrap 演算法計算 95% 信賴區間，自動標定錯誤率首次突破 20% 的崩壞點。

## 2\. 功能需求與範圍界定

* 資料準備、清洗與格式轉換模組：  
  * 介接 Taiwan-Tongues-ASR-CE 之 zhtw 測試集（原始約 1.32k 筆），保留原始欄位中的 client\_id（說話者代碼）、age（年齡）、gender（性別）與 locale。  
  * 強制資料清洗：自動過濾並剔除資料集中混雜的 locale=zh-cn 簡體中文列，確保基準集語系純淨。  
  * 音訊統一解碼：因原始資料集音檔為 .mp3 有損壓縮格式，前處理管線統一將其解碼轉換為 16kHz 單聲道 PCM .wav 檔；報告中須明確註記後續低位元率編碼測試屬於「二次壓縮」。  
* 單因子聲學劣化與幻覺對照引擎（degrade.py）：支援五類可控物理劣化（背景雜訊混音、RIR 空間混響、不變調語速伸縮、8kHz 電話低音質二次壓縮、音量增益與削波破音），並新增純靜音（Silence）與純噪音（Noise-only）對照組樣本，提供判定無語音輸入下「錯誤生成」的客觀基準。  
* ASR 統一轉接層（Unified Adapter）：鎖定標準介面簽名為 transcribe(audio\_path: str, lang: str \= "zh") \-\> Transcription，回傳結構化 Transcription 物件（含辨識文字、指定語言、偵測語言、推論耗時與錯誤資訊）。首波實作 whisper\_local.py（本機開源 Whisper 模型）作為基準受測對象。  
* 華語正規化與多維度評分模組（scoring.py）：  
  * 實作文字正規化（全半形、標點符號、繁簡統一、中文數字與阿拉伯數字轉換、語助詞過濾設定）。  
  * 計算字錯率（CER）及替換、刪除、插入字數，額外標記「同音異字錯誤」及依據純靜音／純噪音對照組判定的「幻覺標記（hallucination\_flag）」。  
  * 群集重抽樣（Cluster Bootstrap）：指定以說話者（client\_id）為單位進行重抽樣，計算錯誤率的 95% 信賴區間，避免同一說話者多句樣本造成的統計偏差。  
* 實驗排程與斷點續跑（run\_experiment.py）：依據 config.yaml 批次執行任務並即時寫入 SQLite（results.db）與 CSV（results.csv），完整記錄解碼參數，程式中斷重啟時自動比對已完成紀錄並跳過。  
* 自動化 HTML 診斷報告（report.py）：產出單頁可分享的 report.html，包含崩壞點摘要表、信賴區間折線圖、說話者／年齡／性別分組統計、二次壓縮實驗註記與工程改善建議。

### 第二階段：模型橫向比較與選填台語擴充

* 比較模型導入（Taiwan-Tongues-ASR-CE）：實作 taiwan\_tongues\_ce.py 轉接器，串接 Taiwan-Tongues-ASR-CE 純推論版（faster-whisper / CTranslate2 架構，支援語言碼 zh 與 nan），與第一階段 Whisper 基準進行全維度橫向比較，並針對最敏感的兩個因子（如「雜訊 × 語速」）執行雙因子交叉熱度圖測試。  
* 台語（Hokkien）評測模組（選填／保留未來擴充）：台語評測列為選填擴充功能，核心資料結構與介面契約於第一階段即完整預留，確保未來啟用時無需更動主線程式：  
  * 介接 Taiwan-Tongues-ASR-CE 之 hokkien 測試集（同樣執行 locale=zh-cn 過濾清洗與單聲道 WAV 解碼），manifest.csv 分離儲存標準漢字（ref\_text）與台語拼音及多組可接受拼音變體（ref\_pinyin\_variants）。  
  * 評分指標設計：以拼音音節錯誤率為主、漢字 CER 為輔，計算含聲調音節錯誤率（ser\_tone）、忽略聲調音節錯誤率（ser\_base）、純聲調錯誤數（pure\_tone\_err）、多拼音變體最佳匹配編號（matched\_variant\_id）、輸出是否含拼音標記（has\_pinyin\_output）及漢字輔助字錯率（han\_cer）。  
  * 音節長度分組：因應台語測試集包含大量 1–2 音節短詞，評估時依語句音節長度分組（如 1–2 音節短句 vs. 3 音節以上長句）統計誤差分布。  
  * 語種標籤精簡：lang 欄位保留 zh、nan、zh-nan 與 zh-en，刪除原規劃中之 zh-ja 標籤。

## 3\. 系統架構與技術規格

### 系統管線與資料流

系統採用高度解耦的管線（Pipeline）設計，確保資料清洗、劣化演算法、ASR 模型與評分邏輯各自獨立，方便模組化開發與測試：

* 1\. 設定檔驅動（config.yaml）：定義資料集路徑、清洗過濾規則、劣化條件與強度梯度、固定解碼參數、受測與比較模型清單及輸出位置。  
* 2\. 資料準備與清洗模組（scripts/prepare\_dataset.py）：載入 Taiwan-Tongues-ASR-CE（zhtw / 選填 hokkien），剔除 locale=zh-cn 雜訊列，將原始 MP3 解碼轉為 16kHz 單聲道 WAV，輸出標準化 manifest.csv。  
* 3\. 聲學劣化與對照引擎（src/degrade.py）：讀取乾淨單聲道 WAV，批次生成五維度劣化音檔，並同步產出純靜音與純噪音對照組音檔。  
* 4\. ASR 統一轉接層（src/asr\_adapters/）：透過鎖定介面 transcribe(audio\_path, lang) \-\> Transcription 隔離模型相依性；首波執行本機 whisper\_local.py，比較階段執行 taiwan\_tongues\_ce.py。  
* 5\. 正規化與評分模組（src/scoring.py）：執行文字／拼音正規化，計算華語 CER、同音字與幻覺標記（及選填台語 ser\_tone / ser\_base / han\_cer），並以說話者為單位執行 Cluster Bootstrap。  
* 6\. 結果資料庫與自動化報告（run\_experiment.py → report.py）：即時寫入 results.db 與 results.csv 支援斷點續跑，最終編譯生成單頁互動式 report.html。

### 劣化條件與對照組參數規格

| 測試維度 | 實作方式 | 測試強度梯度與實驗註記 |
| :---- | :---- | :---- |
| 背景雜訊 noise | 混入咖啡廳、街道、風扇與人聲環境噪音素材 | 訊噪比 SNR：20 / 10 / 5 / 0 / \-5 dB |
| 空間混響 reverb | 房間脈衝響應（RIR）卷積模擬不同室內聲學空間 | 混響時間 RT60：0.2s（小房間）至 1.2s（大廳） |
| 語速變化 speed | 時間伸縮演算法（維持原始音高不變調） | 播放倍率：0.7x / 1.0x / 1.3x / 1.6x / 2.0x |
| 低品質音訊 codec | 降低取樣率至 8kHz 窄頻電話音質並套用低位元率編碼 | 二次壓縮註記：原始 MP3 已屬有損壓縮，轉 WAV 後再編碼等於二次壓縮，報告須明確標註 |
| 音量與破音 gain | 增益衰減模擬遠距微弱人聲，過度放大造成訊號削波失真 | 增益範圍：-30 dB（極小聲）至 \+15 dB（嚴重削波） |
| 幻覺對照組 control | 生成無語音訊號之純數位靜音與純環境背景噪音樣本 | 用於驗證無語音輸入下模型憑空生成文字之幻覺觸發率 |

### 技術選型與理由

| 模組用途 | 選定技術 | 選型理由 |
| :---- | :---- | :---- |
| 核心語言 | Python 3.10+ | 音訊處理與語音辨識生態完整，型別標註清晰，利於模組化協作與自動化測試。 |
| 音訊處理 | ffmpeg、numpy、scipy、librosa | 支援將原始 MP3 精準解碼為 16kHz 單聲道 WAV，並執行 SNR 混音、RIR 卷積與音高不變時間伸縮。 |
| ASR 推論引擎 | faster-whisper / CTranslate2 | 同時支援首波本機開源 Whisper 基準模型與比較組 Taiwan-Tongues-ASR-CE 純推論權重（zh / nan 語言碼），推論效率高且參數可控。 |
| 文字與拼音評分 | jiwer、OpenCC、自訂華語與台語正規化器 | 精準計算字元與音節編輯距離，處理繁簡與數字對齊，並支援台語多拼音變體最佳匹配（選填擴充）。 |
| 資料與圖表 | pandas、SQLite、Plotly、Jinja2 | SQLite 支援千筆級實驗斷點查詢；Plotly 搭配 Jinja2 可生成無外部相依的單頁互動式 HTML 報告。 |
| 工程治理規範 | YAML、Git、AGENTS.md | 將目錄規範、介面契約 transcribe(audio\_path, lang) \-\> Transcription 與資料欄位寫入 AGENTS.md，防止程式發散。 |

 

### 專案目錄結構

asr-probe/

├── AGENTS.md                   \# AI 協作規範與介面契約（鎖定函式簽名與資料欄位）

├── README.md                   \# 專案說明與 10 分鐘快速上手指南

├── config.yaml                 \# 實驗參數設定（隨機種子、清洗規則、劣化梯度、受測與比較模型）

├── requirements.txt            \# Python 套件相依清單

├── .gitignore                  \# 排除原始語料、暫存劣化音檔與本地資料庫

├── scripts/

│   └── prepare\_dataset.py      \# 下載 Taiwan-Tongues-ASR-CE、過濾 zh-cn 並轉為單聲道 WAV

├── data/

│   ├── raw\_mp3/                \# 原始下載之 MP3 語料（列入 .gitignore）

│   ├── clean\_wav/              \# 清洗並解碼後之 16kHz 單聲道標準 WAV 音檔

│   ├── noise/                  \# CC 授權環境噪音素材（咖啡廳、街道、風扇等）

│   ├── rir/                    \# 房間脈衝響應（RIR）音檔（模擬小房間至大廳混響）

│   ├── demo/                   \# 團隊自錄或合成之無版權爭議示範語料（供 10 分鐘快速驗證）

│   └── manifest.csv            \# 清洗後之標準語料清單（含漢字、選填拼音變體與說話者屬性）

├── src/

│   ├── \_\_init\_\_.py

│   ├── degrade.py              \# 五維度聲學劣化引擎 \+ 純靜音／純噪音幻覺對照組生成器

│   ├── asr\_adapters/

│   │   ├── base.py             \# 轉接器抽象基底類別與 Transcription 回傳資料結構定義

│   │   ├── whisper\_local.py    \# 首波基準受測模型：本機開源 Whisper 實作

│   │   └── taiwan\_tongues\_ce.py\# 第二階段比較模型：Taiwan-Tongues-ASR-CE 純推論版實作

│   ├── scoring.py              \# 華語正規化與 CER 評分、Cluster Bootstrap、選填台語拼音評分

│   ├── run\_experiment.py       \# 批次實驗排程與斷點續跑控制器

│   └── report.py               \# 崩壞點偵測與視覺化 HTML 報告生成腳本

├── templates/

│   └── report\_template.html    \# Jinja2 \+ Plotly 單頁互動診斷報告模板

└── outputs/

    ├── audio/                  \# 批次生成的劣化與對照音檔（可重現，列入 .gitignore）

    ├── results.db              \# SQLite 實驗紀錄庫（支援中斷續跑與快速查詢）

    ├── results.csv             \# 匯出的結構化實驗數據表

    └── report.html             \# 最終產出的自動化診斷報告

 

### 核心資料檔案欄位結構

| 欄位名稱 | 必填／選填 | 欄位說明與格式範例 |
| :---- | :---- | :---- |
| sample\_id | 必填 | 語音樣本唯一編號（如 ZHTW\_0001、NAN\_0001） |
| audio\_path | 必填 | 解碼後之 16kHz 單聲道 WAV 相對路徑（如 data/clean\_wav/zhtw/0001.wav） |
| ref\_text | 必填 | 標準正確漢字文本（華語與台語漢字皆存於此欄） |
| ref\_pinyin\_variants | 選填 | 台語標準拼音與可接受多拼音變體（JSON 陣列格式，僅台語擴充模組使用） |
| client\_id | 必填 | 匿名說話者代碼（源自資料集 client\_id，作為 Cluster Bootstrap 群集重抽樣單位） |
| age / gender | 選填 | 說話者年齡區間與性別標籤（源自資料集原始欄位，供分組統計使用） |
| locale | 必填 | 原始語系標籤（經清洗管線確認排除 zh-cn 後保留） |
| sentence\_type | 選填 | 句型難點標籤（數字日期／人名地名／同音字／短詞或長句） |
| lang | 必填 | 受測語種標記（支援 zh、nan、zh-nan、zh-en） |

 

| 欄位名稱 | 適用範圍 | 欄位說明 |
| :---- | :---- | :---- |
| exp\_id / sample\_id | 全實驗通用 | 實驗組合唯一鍵（用於斷點續跑比對）與關聯之樣本編號 |
| condition\_type / intensity | 全實驗通用 | 劣化維度（noise / reverb / speed / codec / gain / control）與強度參數 |
| model\_name | 全實驗通用 | 受測 ASR 模型名稱與版本（如 whisper-small 或 taiwan-tongues-asr-ce） |
| requested\_lang / detected\_lang | 全實驗通用 | 呼叫 transcribe() 時傳入的目標語言碼，以及模型實際偵測回傳的語言碼 |
| decode\_params | 全實驗通用 | 推論解碼參數序列（如 {"temperature": 0, "beam\_size": 5}），確保實驗可重現性 |
| ref\_norm / hyp\_norm | 全實驗通用 | 經正規化處理後的標準文字與模型辨識文字 |
| cer / sub\_cnt / del\_cnt / ins\_cnt | 華語主線 | 華語字錯率（CER）及替換、刪除、插入錯誤字數統計 |
| homophone\_err / hallucination\_flag | 華語主線 | 同音異字錯誤次數，以及於純靜音／純噪音對照組下憑空生成文字之幻覺標記 |
| ser\_tone / ser\_base / pure\_tone\_err | 台語選填擴充 | 台語含聲調音節錯誤率、忽略聲調音節錯誤率及純聲調錯誤音節數 |
| matched\_variant\_id / has\_pinyin\_output / han\_cer | 台語選填擴充 | 多拼音變體取最佳之變體編號、模型輸出是否含拼音標記，以及台語漢字輔助字錯率 |
| latency\_ms | 全實驗通用 | 單句推論耗時（毫秒） |

 

## 4\. 介面與報告視覺規劃

本工具以命令列（CLI）與 config.yaml 設定檔驅動執行，最終產出的 report.html 採用四層資訊架構，確保技術與非技術讀者皆能快速掌握測試結論與實驗限制：

* 區塊一：執行摘要與方法學註記  
  * 呈現 Whisper 基準與 Taiwan-Tongues-ASR-CE 比較模型最脆弱的 Top 3 聲學條件與工程改善建議。  
  * 明確揭露實驗方法學前提：包含資料清洗過濾 locale=zh-cn 紀錄、MP3 轉 WAV 後窄頻編碼屬於「二次壓縮」效應，以及說話者單位 Cluster Bootstrap 統計設定。  
* 區塊二：量化趨勢與多維度圖表（Plotly 互動圖表）  
  * 圖 1 至圖 3：雜訊強度（SNR）、語速倍率（Speed）與混響時間（RT60）對錯誤率折線圖（附說話者單位 Cluster Bootstrap 95% 信賴區間陰影，並疊加 Whisper 與 Taiwan-Tongues-ASR-CE 比較曲線）。  
  * 圖 4：劣化條件 × 句型類別（數字／人名／同音字）錯誤熱度圖。  
  * 圖 5：說話者（client\_id）／年齡（age）／性別（gender）分組錯誤率長條圖（附各分組樣本數與群集數標註；不列出口音分組）。  
  * 圖 6（選填台語擴充啟用時顯示）：台語 ser\_tone / ser\_base 與音節長度分組（1–2 音節短詞 vs. 多音節長句）錯誤率比較圖。  
* 區塊三：模型崩壞點（Breaking Point）速查表  
  * 彙整各模型在背景雜訊、語速、混響、二次壓縮與音量破音維度下，錯誤率首次突破 20% 的臨界門檻，並並列純靜音／純噪音對照組之幻覺觸發率。  
* 區塊四：典型錯誤案例與落地建議  
  * 展示標準文字、模型辨識結果、錯誤分類標籤（同音字誤判、純噪音幻覺、二次壓縮失真等），並提供實務工程改善建議（如前端降噪門檻設定、語速過快提示機制）。

## 5\. 專案時程與里程碑

| 週次 | 階段目標 | 核心交付物（Deliverables） | 驗收標準 |
| :---- | :---- | :---- | :---- |
| 第 1 週 | 契約鎖定與端到端最小閉環（MVP） | 修訂版 AGENTS.md、transcribe(audio\_path, lang) \-\> Transcription 基底介面、whisper\_local.py、無版權 data/demo/ 示範語料 | 使用 10 句自錄示範音檔加上 5 種雜訊強度，成功跑通管線並產出第一張「SNR vs CER」折線圖。 |
| 第 2 週 | 語料清洗管線與華語文字正規化 | scripts/prepare\_dataset.py、清洗後之 zhtw manifest.csv、華語正規化模組 | 完整過濾 locale=zh-cn 雜訊列並將 MP3 解碼轉為 16kHz 單聲道 WAV；正規化通過 20 筆人工抽查無格式假性錯誤。 |
| 第 3 週 | 完整聲學劣化與幻覺對照引擎 | src/degrade.py（五類聲學劣化 \+ 純靜音／純噪音對照組生成器） | 5 種劣化條件與純靜音／純噪音對照組皆可透過 config.yaml 精準控制強度並批次生成音檔。 |
| 第 4 週 | 批次實驗排程與斷點續跑 | src/run\_experiment.py、SQLite / CSV 儲存層（含 decode\_params 與預留台語欄位） | 執行 Whisper 萬筆級別測試時，手動中斷程式後重啟可無縫比對 exp\_id 接續執行，不重複計算。 |
| 第 5 週 | 群集統計分析與錯誤分類引擎 | src/scoring.py（說話者單位 Cluster Bootstrap、崩壞點偵測、同音字與幻覺判定） | 系統能以 client\_id 為單位計算 95% 信賴區間，自動標定各維度崩壞門檻並區分同音誤字與對照組幻覺。 |
| 第 6 週 | 比較模型導入與雙因子分析 | taiwan\_tongues\_ce.py 純推論版轉接器、雙因子交叉熱度圖模組 | 完成「Whisper vs Taiwan-Tongues-ASR-CE」同條件對比圖；評估華語主線穩定度並決定是否啟用選填台語擴充。 |
| 第 7 週 | 自動化 HTML 報告與選填台語實驗 | src/report.py、Jinja2 互動報告模板（含二次壓縮註記與選填 hokkien 拼音評測） | 產出完整互動式 report.html；若啟用台語模組，完成 hokkien 清洗集之多拼音變體與音節長度分組統計。 |
| 第 8 週 | 文件收斂、外部測試與作品發布 | 完整 README.md、無版權示範資料集驗證腳本、Git 儲存庫清理 | 邀請外部開發者實際試用，確保複製專案後 10 分鐘內能成功執行示範流程並產出完整報告。 |

## 6\. 風險評估與驗收標準

| 風險項目 | 影響程度 | 具體應對對策與驗收標準 |
| :---- | :---- | :---- |
| 測試集資料污染（Data Contamination） | 高 | Taiwan-Tongues-ASR-CE 衍生自 Common Voice 等公開語料，受測模型（Whisper 或比較模型）可能於訓練階段見過部分語句，導致乾淨音檔基準 CER 偏低。對策：分析重點鎖定「相對劣化斜率與崩壞點門檻」而非單一乾淨基準值，並輔以團隊自錄之全新語料進行交叉驗證。 |
| 語料混雜簡體列與二次壓縮失真 | 高 | 原始資料集混有 locale=zh-cn 紀錄，且原始 MP3 音檔經解碼後再執行窄頻編碼劣化會產生二次壓縮效應。對策：於 prepare\_dataset.py 強制過濾非目標語系並驗證零殘留；報告中針對 codec 維度明確標註「二次壓縮」實驗前提。 |
| 評分格式污染與台語多拼音變體 | 高 | 華語數字與繁簡格式易造成假性錯誤；選填台語模組存在漢字與拼音混用及多變體差異。對策：華語正規化須通過 20 筆人工抽查；台語採「拼音音節錯誤率（ser\_tone / ser\_base）為主、多變體取最佳匹配、漢字 han\_cer 為輔」，並依 1–2 音節短詞與長句分組統計。 |
| 實驗耗時過長與樣本非獨立性 | 中 | 全量雙模型測試運算耗時，且同一說話者多句語料具相關性。對策：固定解碼參數（temperature=0）並依賴斷點續跑機制；統計推論強制採用說話者（client\_id）為單位之 Cluster Bootstrap 重抽樣。 |

