# InvoiceAI

AI invoice / receipt / expense extractor for shops and freelancers. Built with Streamlit, Gemini or Claude vision, and SQLite.

## Run locally
    pip install -r requirements.txt
    export GEMINI_API_KEY=AIza...      # Windows: set GEMINI_API_KEY=AIza...
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Push app.py and requirements.txt to a GitHub repo.
2. share.streamlit.io -> New app -> pick the repo -> main file: app.py
3. App settings -> Secrets: add GEMINI_API_KEY and FREE_SCANS.

## Note on data persistence
Streamlit Cloud disk is temporary: the SQLite file may reset on restart/redeploy.
For real customers use persistent storage (Render/Railway disk, a VPS, or Supabase/Postgres).
Set the DB_PATH environment variable to change the database location.
