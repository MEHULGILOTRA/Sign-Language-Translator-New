from datetime import datetime, timezone
from typing import List

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/history", tags=["history"])

_MAX_HISTORY = 100
_history: List[dict] = []


class HistoryEntry(BaseModel):
    text:          str = Field(..., min_length=1, max_length=2000)
    session_label: str = Field("", max_length=64)


class HistoryRecord(BaseModel):
    id:            int
    text:          str
    session_label: str
    saved_at:      str


@router.post("", response_model=HistoryRecord, summary="Save a sentence to history")
async def save_history(entry: HistoryEntry):
    record: dict = {
        "id":            len(_history) + 1,
        "text":          entry.text.strip(),
        "session_label": entry.session_label.strip(),
        "saved_at":      datetime.now(timezone.utc).isoformat(),
    }
    _history.append(record)
    while len(_history) > _MAX_HISTORY:
        _history.pop(0)
    return record


@router.get("", response_model=List[HistoryRecord], summary="List saved sentences")
async def list_history(limit: int = 50, offset: int = 0):
    limit = min(limit, _MAX_HISTORY)
    return list(reversed(_history))[offset: offset + limit]


@router.delete("", summary="Clear all history")
async def clear_history():
    _history.clear()
    return {"cleared": True, "message": "Sentence history has been cleared."}


@router.get("/export", response_class=PlainTextResponse, summary="Download history as .txt")
async def export_history():
    if not _history:
        raise HTTPException(status_code=404, detail="No history to export.")
    lines = [f"[{r['saved_at']}] {r['text']}" for r in _history]
    return PlainTextResponse(
        content="\n".join(lines),
        headers={"Content-Disposition": "attachment; filename=sign_history.txt"},
    )


@router.get("/stats", summary="History statistics")
async def history_stats():
    return {
        "total_entries":     len(_history),
        "max_entries":       _MAX_HISTORY,
        "total_characters":  sum(len(r["text"]) for r in _history),
        "total_words":       sum(len(r["text"].split()) for r in _history),
        "oldest":            _history[0]["saved_at"] if _history else None,
        "newest":            _history[-1]["saved_at"] if _history else None,
    }
