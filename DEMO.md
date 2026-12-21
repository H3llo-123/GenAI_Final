# 一鍵執行示範流程驗證（1 分鐘內完成）

本文件提供 **免上傳任何音檔、免下載大型外部語料庫** 的快速驗證指南。系統會直接使用專案內建的無版權示範語料（`data/demo/`）與聲學素材（`data/noise/`、`data/rir/`），於隔離輸出目錄自動完成端到端壓力測試與報告生成。

---

## 內建示範素材說明（無須使用者上傳）

執行時會自動讀取以下已備妥的專案內建檔案：

| 專案路徑 | 內容說明 | 用途 |
| :--- | :--- | :--- |
| [data/demo/demo.tsv](./data/demo/demo.tsv) 與 `data/demo/clips/` | 10 句合成繁體中文示範音檔（涵蓋數字日期、人名地名、同音字、長句、短詞） | 免上傳基準測試語料 |
| `data/noise/` | 4 種無版權合成環境噪音（咖啡廳、街道、風扇、粉紅噪音） | SNR 混音劣化 |
| `data/rir/` | 4 組 RT60（0.2s–1.2s）房間脈衝響應音檔 | 空間混響卷積 |
| `models/whisper-small/` | 本機開源 Whisper Small（若無本機快取則自動載入 `small`） | 首波基準推論模型 |

---

## 一鍵執行方式（二選一，約 25–35 秒完成）

### 方式 A：直接執行一鍵腳本（Windows）

於專案根目錄雙擊或執行 [run_demo.bat](./run_demo.bat)：

```powershell
.\run_demo.bat
```

### 方式 B：直接執行 Python 驗證模組

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_quickstart --config config.yaml --limit 5 --output-dir outputs\demo
```

> 若只想在系統暫存目錄驗證並自動清除暫存檔案，可省略 `--output-dir outputs\demo`。

---

## 流程自動執行的驗證步驟

[scripts/verify_quickstart.py](./scripts/verify_quickstart.py) 會依序自動完成以下 5 個檢查：

1. **語料讀取與清洗**：讀取 `data/demo/demo.tsv` 與 `DEMO_0001`–`DEMO_0005` 音檔，執行 `locale=zh-cn` 過濾與 16kHz 單聲道 WAV 轉檔，寫入隔離目錄 `outputs/demo/manifest.csv`。
2. **五維度劣化與幻覺對照生成**：對每個樣本自動生成背景雜訊（SNR 20 至 -5 dB）、空間混響（RT60 0.2s 至 1.2s）、語速伸縮（0.7x 至 2.0x）、8kHz 二次壓縮（16 / 8 kbps）、音量增益與削波（-30 至 +15 dB）以及純靜音／純噪音對照組（共 **120 筆**任務）。
3. **ASR 推論與斷點紀錄**：呼叫 `whisper-small` 完成 120 筆辨識並寫入 `outputs/demo/results.db` 與 `outputs/demo/results.csv`，驗證零推論錯誤且不會覆蓋正式實驗區 `outputs/results.db`。
4. **華語正規化與統計評分**：計算 CER、替換／刪除／插入字數、同音異字錯誤與對照組幻覺標記，並執行說話者單位（`client_id`）Cluster Bootstrap 95% 信賴區間與 20% 崩壞點偵測。
5. **互動診斷報告產出**：產生獨立單頁 HTML 報告 `outputs/demo/report.html`（內含 Plotly 互動圖表、崩壞點速查表與錯誤分類標籤）。

---

## 產出成果檢視

執行成功後終端機將顯示 `[Quickstart] PASS: 120 rows evaluated...`（總耗時約 26 秒），可直接以瀏覽器開啟以下輸出檔案檢視結果：

- `outputs/demo/report.html`：示範流程視覺化互動診斷報告
- `outputs/demo/results.csv`：120 筆示範實驗結構化數據表
- `outputs/demo/results.db`：示範流程 SQLite 紀錄庫（支援 `exp_id` 斷點續跑）

> 若同時需要驗證單元與整合測試（無需真實音檔或使用者輸入），可執行：
> ```powershell
> .\.venv\Scripts\python.exe -m pytest -v tests
> ```
