# VoiceBridge AI — Backend

FastAPI + PostgreSQL (Neon) + SQLAlchemy 2.0 + Alembic + Groq Whisper STT + Google Gemini Translation + Piper / Indic-TTS + LiveKit Server SDK.

## Local Development

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
python -m pytest -v
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Deploy to Render (Docker)

1. Push this `backend` folder to its own GitHub repository (`.gitignore` excludes `.env`, `.venv/`, `piper/`, `voices/`).
2. In Render → **New** → **Web Service** → select your backend repo.
3. Runtime: **Docker** (`Dockerfile` installs Piper Linux binary + English ONNX voice and runs `alembic upgrade head` automatically on startup).
4. Set Environment Variables:
   - `APP_ENV=production`
   - `DEBUG=false`
   - `DATABASE_URL=postgresql+psycopg://<USER>:<PASSWORD>@<HOST>/neondb?sslmode=require`
   - `CORS_ORIGINS=https://<your-frontend>.vercel.app`
   - `GEMINI_API_KEY=...`
   - `GEMINI_MODEL=gemini-3.5-flash-lite`
   - `GROQ_API_KEY=...`
   - `GROQ_WHISPER_MODEL=whisper-large-v3-turbo`
   - `LIVEKIT_URL=wss://<your-project>.livekit.cloud`
   - `LIVEKIT_API_KEY=...`
   - `LIVEKIT_API_SECRET=...`
   - `ENGLISH_TTS_PROVIDER=piper`
   - `TAMIL_TTS_PROVIDER=indic_tts`
   - `INDIC_TTS_URL=...` (optional until Tamil TTS microservice is deployed)
5. Health check path: `/api/health`
