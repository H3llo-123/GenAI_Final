# ASR 弱點探測工具（ASR Stress-Test Lab）

自動化聲學劣化壓力測試、崩壞點定位與跨模型基準評估框架。

詳細設計規格、介面契約與資料欄位定義請參閱 [AGENTS.md](./AGENTS.md)。

## 目錄結構

```text
├── AGENTS.md                   # AI 協作規範與介面契約（鎖定函式簽名與資料欄位）
├── README.md                   # 專案說明與 10 分鐘快速上手指南
├── config.yaml                 # 實驗參數設定（隨機種子、清洗規則、劣化梯度、受測與比較模型）
├── requirements.txt            # Python 套件相依清單
├── .gitignore                  # 排除原始語料、暫存劣化音檔與本地資料庫
├── scripts/
│   ├── prepare_dataset.py      # 載入 Taiwan-Tongues-ASR-CE（支援 WebDataset .tar / TSV）、過濾 zh-cn 並轉為 16kHz 單聲道 WAV
│   └── verify_quickstart.py    # 10 分鐘無版權示範資料集一鍵端到端驗證腳本
├── data/
│   ├── raw_mp3/                # 原始下載之 MP3 語料（如 Taiwan-Tongues-ASR-CE-dataset/）
│   ├── clean_wav/              # 清洗並解碼後之 16kHz 單聲道標準 WAV 音檔
│   ├── noise/                  # 無版權環境噪音素材（咖啡廳、街道、風扇、粉紅噪音）
│   ├── rir/                    # 房間脈衝響應（RIR）音檔（模擬 RT60 0.2s 至 1.2s 混響）
│   ├── demo/                   # 無版權爭議示範語料（供 10 分鐘快速驗證）
│   └── manifest.csv            # 清洗後之標準語料清單（含漢字、句型標籤與說話者屬性）
├── src/
│   ├── __init__.py
│   ├── degrade.py              # 五維度聲學劣化引擎 + 純靜音／純噪音幻覺對照組生成器
│   ├── asr_adapters/
│   │   ├── __init__.py
│   │   ├── base.py             # Transcription 資料結構與 ASRAdapter 抽象基底類別
│   │   ├── whisper_local.py    # 首波基準受測模型：本機開源 Whisper（預設 whisper-small）
│   │   └── taiwan_tongues_ce.py# 第二階段比較模型：Taiwan-Tongues-ASR-CE 純推論版
│   ├── scoring.py              # 華語正規化、CER/同音字評分、Cluster Bootstrap 與選填台語拼音評分
│   ├── run_experiment.py       # 批次實驗排程與 SQLite/CSV 斷點續跑控制器
│   └── report.py               # 崩壞點偵測與視覺化 HTML 報告生成腳本
├── templates/
│   └── report_template.html    # Jinja2 + Plotly 單頁互動診斷報告模板
├── tests/
│   ├── test_pipeline.py        # 正規化、劣化引擎、評分與續跑單元測試
│   └── test_integration.py     # Tar 語料清洗與端到端報告整合測試
└── outputs/
    ├── audio/                  # 批次生成的劣化與對照音檔（可重現，列入 .gitignore）
    ├── results.db              # SQLite 實驗紀錄庫（支援中斷續跑與快速查詢）
    ├── results.csv             # 匯出的結構化實驗數據表
    └── report.html             # 最終產出的自動化診斷報告
```

## 10 分鐘快速上手

### 1. 安裝套件

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 一鍵執行示範流程驗證（1 分鐘內完成）

使用 `data/demo/` 無版權示範語料執行完整「資料解碼 → 聲學劣化與幻覺對照 → 模型推論 → 報告生成」閉環（免上傳任何檔案，不會覆蓋正式實驗資料；完整說明見 [DEMO.md](./DEMO.md)）：

```powershell
.\run_demo.bat
```

或以 Python 執行（於隔離暫存目錄執行並自動清理）：

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_quickstart --config config.yaml --limit 5
```

### 3. 準備正式語料並執行壓力測試

1. 將原始語料置於 `data/raw_mp3/`（例如 `data/raw_mp3/Taiwan-Tongues-ASR-CE-dataset/test/test-000000.tar`），執行清洗、過濾 `locale=zh-cn` 與 16kHz 單聲道 WAV 轉檔：

   ```powershell
   .\.venv\Scripts\python.exe scripts/prepare_dataset.py --config config.yaml
   ```

2. 執行批次壓力測試（支援依 `exp_id` 斷點續跑）：

   ```powershell
   .\.venv\Scripts\python.exe -m src.run_experiment --config config.yaml
   ```

   > 第二階段比較模型 `Taiwan-Tongues-ASR-CE` 權重請放至 `models/taiwan-tongues-asr-ce`（取自 [adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0](https://huggingface.co/adi-gov-tw/Taiwan-Tongues-ASR-CE-v1.0)），並於 `config.yaml` 啟用 `models.taiwan_tongues_ce.enabled: true` 與 `degradations.two_factor.enabled: true`。

3. 產出互動式診斷報告：

   ```powershell
   .\.venv\Scripts\python.exe -m src.report --config config.yaml
   ```

執行完成後開啟 `outputs/report.html` 即可檢視崩壞點摘要、說話者單位 Cluster Bootstrap 95% 信賴區間折線圖、雙因子熱度圖、方法學／二次壓縮註記與典型錯誤案例。

### 4. 執行自動化測試

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests
```
