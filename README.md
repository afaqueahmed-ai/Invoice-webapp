# InvoiceAI

AI invoice / receipt / expense extractor (Shop + Freelancer) — Streamlit + Claude vision + SQLite.

## Local run
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=sk-ant-...      # Windows: set ANTHROPIC_API_KEY=...
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Folder GitHub repo mein push karein (app.py, requirements.txt).
2. share.streamlit.io -> New app -> repo select -> main file: app.py
3. App settings -> Secrets mein ANTHROPIC_API_KEY aur FREE_SCANS dalein.

## Zaroori note (data persistence)
Streamlit Cloud ka disk temporary hai: app restart/redeploy par SQLite file reset ho sakti hai.
Real customers ke liye persistent storage use karein (Render/Railway disk, VPS, ya Supabase/Postgres).
DB path badalne ke liye env var DB_PATH set karein.
