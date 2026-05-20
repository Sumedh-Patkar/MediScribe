import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from soap_extractor import build_prompt, build_transcript

load_dotenv()

API_KEY = os.environ["ASSEMBLYAI_API_KEY"]


# ── Database ──────────────────────────────────────────────────────────────────

def init_db():
    with sqlite3.connect("sessions.db") as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                started_at  REAL,
                ended_at    REAL,
                transcript  TEXT,
                soap_note   TEXT
            )"""
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(lifespan=lifespan)


# ── Streaming token ───────────────────────────────────────────────────────────

@app.get("/api/token")
async def get_token():
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            "https://streaming.assemblyai.com/v3/token?expires_in_seconds=600",
            headers={"Authorization": API_KEY},
        )
        resp.raise_for_status()
    return resp.json()


# ── SOAP extraction (called by browser after every N turns) ───────────────────

@app.post("/api/extract")
async def extract(body: dict, final: bool = False):
    turns = body.get("turns", [])
    soap  = await run_extraction(turns, final=final)
    return {"soap": soap or {}}


# ── Session persistence ───────────────────────────────────────────────────────

@app.get("/api/sessions")
async def list_sessions():
    with sqlite3.connect("sessions.db") as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, started_at, ended_at, soap_note "
            "FROM sessions ORDER BY started_at DESC LIMIT 30"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    with sqlite3.connect("sessions.db") as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if not row:
        raise HTTPException(404, "Session not found")
    return dict(row)


@app.post("/api/sessions/{session_id}")
async def save_session(session_id: str, body: dict):
    with sqlite3.connect("sessions.db") as conn:
        conn.execute(
            "INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?)",
            (
                session_id,
                body.get("started_at", time.time()),
                time.time(),
                json.dumps(body.get("turns", [])),
                json.dumps(body.get("soap", {})),
            ),
        )
    return {"ok": True}


# ── LLM extraction ────────────────────────────────────────────────────────────

async def run_extraction(turns: list, final: bool = False) -> dict | None:
    transcript = build_transcript(turns)
    if not transcript.strip():
        return None

    payload = build_prompt(transcript, final=final)
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://llm-gateway.assemblyai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()

        content = resp.json()["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        result = json.loads(content)
        print(f"[extraction ok] {list(result.keys())}")
        return result

    except Exception as exc:
        print(f"[extraction error] {exc}")
        return None


# ── Static files ──────────────────────────────────────────────────────────────

app.mount("/", StaticFiles(directory="static", html=True), name="static")
