from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config
from src.generation.answer import IncidentCopilot

app = FastAPI(title="Incident Copilot", version="0.2.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


@lru_cache(maxsize=1)
def get_copilot() -> IncidentCopilot:
    return IncidentCopilot()


@app.get("/health")
def health():
    return {"status": "ok", "retrieval_mode": config.RETRIEVAL_MODE, "llm_provider": config.LLM_PROVIDER}


@app.post("/ask")
def ask_question(req: AskRequest):
    try:
        return get_copilot().ask(req.question).to_dict()
    except FileNotFoundError as e:  # index not built yet
        raise HTTPException(status_code=503, detail=str(e)) from e
    except RuntimeError as e:  # LLM backend unreachable / misconfigured
        raise HTTPException(status_code=502, detail=str(e)) from e
