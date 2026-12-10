"""AI Roundtable — v5 (design and drafts by DeepSeek, assembled and
verified by Muse).

The connect step works like Muse's own: the main page only has
"Connect" buttons and connection states. Clicking one opens a SEPARATE
secure page (/connect/{provider}) — the only place a key is entered.
Keys live in credentials.json, apart from the public metadata in
connections.json, and are never returned to the browser: the API only
exposes provider, model and state.

Debate flow (unchanged): Turn 1 — selected AIs answer independently
(parallel). Turn 2 — they read each other and refine. Final — a judge
merges everything into the best result.

Run:  uvicorn main:app --host 0.0.0.0 --port 8000
"""
import asyncio
import json
import os
import uuid

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
CONNECTIONS_FILE = os.path.join(HERE, "connections.json")
CREDENTIALS_FILE = os.path.join(HERE, "credentials.json")
TIMEOUT = 180.0
NUM_PREDICT = 300
MAX_CONNECTIONS = 3

PROVIDERS = {
    "openai":    {"label": "OpenAI (ChatGPT)", "base_url": "https://api.openai.com/v1", "needs_key": True, "portal": "https://platform.openai.com/api-keys"},
    "anthropic": {"label": "Anthropic (Claude)", "base_url": "https://api.anthropic.com", "needs_key": True, "portal": "https://console.anthropic.com/settings/keys"},
    "deepseek":  {"label": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "needs_key": True, "portal": "https://platform.deepseek.com/api_keys"},
    "google":    {"label": "Google (Gemini)", "base_url": "https://generativelanguage.googleapis.com/v1beta", "needs_key": True, "portal": "https://aistudio.google.com/app/apikey"},
    "groq":      {"label": "Groq", "base_url": "https://api.groq.com/openai/v1", "needs_key": True, "portal": "https://console.groq.com/keys"},
    "ollama":    {"label": "Ollama (local)", "base_url": "http://localhost:11434", "needs_key": False, "portal": ""},
    "custom":    {"label": "Custom (OpenAI-compatible)", "base_url": "", "needs_key": True, "portal": ""},
}

app = FastAPI(title="AI Roundtable")


# ---------- storage (metadata and keys kept apart) ----------

def _read_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def load_connections():
    return _read_json(CONNECTIONS_FILE, [])


def save_connections(conns):
    _write_json(CONNECTIONS_FILE, conns)


def load_credentials():
    return _read_json(CREDENTIALS_FILE, {})


def save_credentials(creds):
    _write_json(CREDENTIALS_FILE, creds)


def public_view(conn):
    """What the browser may see: never any key, not even masked."""
    return {
        "id": conn["id"],
        "provider": conn["provider"],
        "provider_label": PROVIDERS.get(conn["provider"], {}).get("label", conn["provider"]),
        "name": conn["model"],
        "model": conn["model"],
        "base_url": conn.get("base_url", ""),
        "connected": True,
    }


def get_full_conn(conn_id):
    """Server-side only: metadata merged with its key for calling."""
    for conn in load_connections():
        if conn["id"] == conn_id:
            full = dict(conn)
            full["api_key"] = load_credentials().get(conn_id, {}).get("api_key", "")
            return full
    return None


# ---------- provider adapters ----------

def client(timeout=TIMEOUT):
    return httpx.AsyncClient(timeout=timeout, trust_env=False)


async def call_openai_compatible(conn, messages):
    base = (conn.get("base_url") or PROVIDERS[conn["provider"]]["base_url"]).rstrip("/")
    headers = {"Authorization": f"Bearer {conn.get('api_key', '')}"}
    payload = {"model": conn["model"], "messages": messages}
    async with client() as http:
        resp = await http.post(f"{base}/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


async def call_anthropic(conn, messages):
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [{"role": m["role"], "content": m["content"]}
             for m in messages if m["role"] != "system"]
    headers = {
        "x-api-key": conn.get("api_key", ""),
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {"model": conn["model"], "max_tokens": 1024, "messages": turns}
    if system:
        payload["system"] = system
    async with client() as http:
        resp = await http.post("https://api.anthropic.com/v1/messages",
                               json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return "".join(part.get("text", "") for part in data.get("content", [])).strip()


async def call_google(conn, messages):
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    parts = [{"text": m["content"]} for m in messages if m["role"] != "system"]
    payload = {"contents": [{"parts": parts}]}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{conn['model']}:generateContent")
    headers = {"x-goog-api-key": conn.get("api_key", ""),
               "Content-Type": "application/json"}
    async with client() as http:
        resp = await http.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    texts = []
    for cand in data.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            if "text" in part:
                texts.append(part["text"])
    return "\n".join(texts).strip()


async def call_ollama(conn, messages):
    base = (conn.get("base_url") or "http://localhost:11434").rstrip("/")
    payload = {
        "model": conn["model"],
        "messages": messages,
        "stream": False,
        "options": {"num_predict": NUM_PREDICT, "temperature": 0.7},
    }
    async with client() as http:
        resp = await http.post(f"{base}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["message"]["content"].strip()


async def dispatch_call(conn, messages):
    provider = conn["provider"]
    if provider in ("openai", "deepseek", "groq", "custom"):
        return await call_openai_compatible(conn, messages)
    if provider == "anthropic":
        return await call_anthropic(conn, messages)
    if provider == "google":
        return await call_google(conn, messages)
    if provider == "ollama":
        return await call_ollama(conn, messages)
    raise ValueError(f"Unknown provider: {provider}")


async def call_seat(conn, messages):
    try:
        content = await dispatch_call(conn, messages)
        return {"id": conn["id"], "name": conn["model"],
                "content": content, "error": None}
    except Exception as exc:
        return {"id": conn["id"], "name": conn["model"],
                "content": None, "error": str(exc)[:300]}


# ---------- prompts ----------

def turn1_prompt(idea):
    return [
        {"role": "system", "content": (
            "You are one expert in a panel of AIs debating an idea. "
            "Give your best, concrete take: what is strong, what is weak, "
            "and your concrete proposal. Be specific, no filler. "
            "Keep it under 200 words.")},
        {"role": "user", "content": f"Idea to debate:\n{idea}"},
    ]


def turn2_prompt(idea, all_answers):
    others = "\n\n".join(
        f"--- {a['name']} ---\n{a['content']}" for a in all_answers if a["content"])
    return [
        {"role": "system", "content": (
            "You are one expert in a panel of AIs. You have read the other "
            "experts' answers. Improve your position: keep what is best, "
            "criticize what is weak (name it), and give your refined, "
            "stronger version. Stay concrete, under 200 words.")},
        {"role": "user", "content": f"Idea:\n{idea}\n\nAnswers from the panel:\n{others}"},
    ]


def judge_prompt(idea, turn2_answers):
    merged = "\n\n".join(
        f"--- {a['name']} ---\n{a['content']}" for a in turn2_answers if a["content"])
    return [
        {"role": "system", "content": (
            "You are the judge of an AI panel debate. Merge the refined "
            "positions into ONE final result: the best version of the idea, "
            "keeping only the strongest points, resolving contradictions, "
            "and ending with concrete next steps. Write it as a clear, "
            "ready-to-use deliverable.")},
        {"role": "user", "content": f"Original idea:\n{idea}\n\nRefined positions:\n{merged}"},
    ]


# ---------- API ----------

class ConnectSaveIn(BaseModel):
    provider: str
    model: str
    api_key: str = ""
    base_url: str = ""


class DebateIn(BaseModel):
    idea: str
    connection_ids: list[str]
    judge_id: str | None = None


@app.get("/")
async def home():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/connect/{provider}", response_class=HTMLResponse)
async def connect_page(provider: str):
    if provider not in PROVIDERS:
        return HTMLResponse("<h1>Unknown provider</h1>", status_code=404)
    spec = PROVIDERS[provider]
    with open(os.path.join(HERE, "connect.html"), encoding="utf-8") as fh:
        page = fh.read()
    page = (page.replace("{{PROVIDER}}", provider)
                .replace("{{PROVIDER_LABEL}}", spec["label"])
                .replace("{{PORTAL_URL}}", spec["portal"])
                .replace("{{NEEDS_KEY}}", "true" if spec["needs_key"] else "false"))
    return HTMLResponse(page)


@app.get("/api/providers")
async def providers():
    return {key: {"label": spec["label"], "needs_key": spec["needs_key"]}
            for key, spec in PROVIDERS.items()}


@app.post("/api/connect/save")
async def connect_save(payload: ConnectSaveIn):
    """The only place a key enters the product — from the secure
    /connect page. The key is stored apart and never returned."""
    if payload.provider not in PROVIDERS:
        return JSONResponse({"error": f"Unknown provider: {payload.provider}"},
                            status_code=400)
    if len(load_connections()) >= MAX_CONNECTIONS:
        return JSONResponse(
            {"error": "Maximum 3 AIs connected at the same time. Remove one first."},
            status_code=400)
    if not payload.model.strip():
        return JSONResponse({"error": "Model is required."}, status_code=400)
    spec = PROVIDERS[payload.provider]
    if spec["needs_key"] and not payload.api_key.strip():
        return JSONResponse({"error": "This provider needs an API key."},
                            status_code=400)
    if payload.provider == "custom" and not payload.base_url.strip():
        return JSONResponse({"error": "Custom provider needs a base_url."},
                            status_code=400)
    conn = {
        "id": uuid.uuid4().hex[:12],
        "provider": payload.provider,
        "model": payload.model.strip(),
        "base_url": payload.base_url.strip(),
    }
    conns = load_connections()
    conns.append(conn)
    save_connections(conns)
    creds = load_credentials()
    creds[conn["id"]] = {"api_key": payload.api_key.strip()}
    save_credentials(creds)
    return public_view(conn)


@app.get("/api/connections")
async def list_connections():
    return [public_view(c) for c in load_connections()]


@app.delete("/api/connections/{conn_id}")
async def delete_connection(conn_id: str):
    conns = load_connections()
    kept = [c for c in conns if c["id"] != conn_id]
    if len(kept) == len(conns):
        return JSONResponse({"error": "Connection not found."}, status_code=404)
    save_connections(kept)
    creds = load_credentials()
    creds.pop(conn_id, None)
    save_credentials(creds)
    return {"deleted": conn_id}


@app.post("/api/connections/{conn_id}/test")
async def test_connection(conn_id: str):
    conn = get_full_conn(conn_id)
    if not conn:
        return JSONResponse({"error": "Connection not found."}, status_code=404)
    result = await call_seat(conn, [{"role": "user", "content": "Reply with exactly: OK"}])
    if result["error"]:
        return {"ok": False, "error": result["error"]}
    return {"ok": True, "sample": (result["content"] or "")[:120]}


@app.post("/api/debate")
async def debate(payload: DebateIn):
    idea = payload.idea.strip()
    if not idea:
        return JSONResponse({"error": "Empty idea."}, status_code=400)
    seats = [c for c in (get_full_conn(i) for i in payload.connection_ids) if c]
    if not seats:
        return JSONResponse({"error": "Select at least one connected AI."},
                            status_code=400)

    turn1 = await asyncio.gather(*[call_seat(s, turn1_prompt(idea)) for s in seats])
    if not any(a["content"] for a in turn1):
        return JSONResponse(
            {"error": "Every selected AI failed in turn 1.", "turn1": turn1},
            status_code=502)

    ok_ids = {a["id"] for a in turn1 if a["content"]}
    turn2 = await asyncio.gather(
        *[call_seat(s, turn2_prompt(idea, turn1)) for s in seats if s["id"] in ok_ids])

    judge = get_full_conn(payload.judge_id) if payload.judge_id else seats[0]
    if judge is None:
        judge = seats[0]
    final = await call_seat(judge, judge_prompt(idea, turn2))
    return {"idea": idea, "turn1": turn1, "turn2": turn2,
            "final": final["content"], "final_error": final["error"]}
