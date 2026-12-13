# 美股超級績效選股系統（Mark Minervini SEPA + 手機網頁 App）

本專案包含：
1. **核心選股程式 (`minervini_screener.py`)**：依據 Mark Minervini《超級績效》8 條趨勢模板自動掃描美股，產出完整 CSV 與前 10 檔財報 JSON。
2. **手機／電腦互動儀表板 (`app.py`)**：使用 Streamlit + Plotly + Gemini API，支援手機瀏覽器隨時調整選股條件、即時重跑、檢視 VCP K 線均線圖、計算 Minervini 停損倉位，以及與 Gemini 深度對話。

---

## 一、本機執行方式（Windows PowerShell）

```powershell
# 啟動虛擬環境
.\.venv\Scripts\Activate.ps1

# 1. 單獨執行選股腳本（更新 output/ 資料）
python minervini_screener.py

# 2. 啟動互動網頁儀表板（電腦瀏覽器開啟 http://localhost:8501）
streamlit run app.py
```

---

## 二、免費部署到手機隨時用（Streamlit Community Cloud）

部署後，你白天在公司／外出直接用手機瀏覽器打開專屬網址（可「加入主畫面」當成 App 用），電腦不用開機也能隨時操控與重跑選股！

### 部署步驟（約 3 分鐘，完全免費）
1. **建立 GitHub 倉庫**：登入 [GitHub](https://github.com/) 建立一個新的 Repository（Public 或 Private 皆可，例如 `minervini-screener`）。
2. **上傳專案檔案**：將此資料夾內檔案推送到 GitHub（`.gitignore` 已自動排除 `.venv/` 與機密金鑰）：
   ```powershell
   git init
   git add app.py minervini_screener.py requirements.txt README.md .gitignore .streamlit/config.toml output/
   git commit -m "Initial Minervini screener & Streamlit mobile app"
   git branch -M main
   git remote add origin https://github.com/<你的帳號>/minervini-screener.git
   git push -u origin main
   ```
3. **一鍵部署到 Streamlit Cloud**：
   - 前往 [share.streamlit.io](https://share.streamlit.io/) 用 GitHub 帳號登入。
   - 點擊 **Create app** → 選擇剛剛的 Repository → Branch 選 `main` → Main file path 填 `app.py` → 點擊 **Deploy**。
4. **（選用）設定免費 Gemini API Key**：
   - 到 [Google AI Studio](https://aistudio.google.com/apikey) 建立免費 API Key。
   - 在 Streamlit Cloud 該 App 的 **Settings → Secrets** 貼上：
     ```toml
     GEMINI_API_KEY = "你的_API_KEY"
     ```
   - 儲存後，你用手機打開網頁即可直接一鍵呼叫 Gemini 聯網分析任何股票（若不填 Key，網頁也內建「一鍵複製完整數據 Prompt」，可直接貼到免費手機版 Gemini App）。

---

## 三、輸出檔案說明

- `output/minervini_passed_all.csv`：全部通過 8 條趨勢模板的美股清單（含 RS、均線、VCP 振幅收縮度與量縮比）
- `output/minervini_top10.json`：排名前 10 檔的技術面＋Yahoo Finance 財報結構化數據
- `output/minervini_top10_report.md`：前 10 檔深度個股研究報告
