from typing import List

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.services.audio_service import get_audio_service
from app.services.metrics_service import (
    AUDIO_EXPORT_COUNTER, NGRAM_SUGGEST_COUNTER, SPELL_CHECK_COUNTER,
)
from app.services.ngram_service import suggest as ngram_suggest
from app.services.spell_service import get_spell_service

router = APIRouter(prefix="/export", tags=["export"])


class AudioRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class SpellRequest(BaseModel):
    letters:       List[str]
    n_suggestions: int   = Field(4, ge=1, le=10)
    cutoff:        float = Field(0.4, ge=0.0, le=1.0)


class NgramRequest(BaseModel):
    letters: List[str]
    n:       int   = Field(5, ge=1, le=10)
    cutoff:  float = Field(0.35, ge=0.0, le=1.0)


@router.post("/audio", summary="Convert text to audio (MP3)")
async def export_audio(req: AudioRequest) -> Response:
    AUDIO_EXPORT_COUNTER.inc()
    svc  = get_audio_service()
    data = svc.text_to_mp3_bytes(req.text.strip())
    if data is None:
        raise HTTPException(status_code=503, detail="Audio generation failed.")
    mime = svc.mime_type(data)
    ext  = "mp3" if "mpeg" in mime else "wav"
    return Response(
        content=data,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="sign_translation.{ext}"'},
    )


@router.post("/spell", summary="Spell-correct a fingerspelled word")
async def spell_correct(req: SpellRequest):
    SPELL_CHECK_COUNTER.inc()
    suggestions = get_spell_service().correct(req.letters, n_suggestions=req.n_suggestions, cutoff=req.cutoff)
    return {"suggestions": suggestions, "input": "".join(req.letters).upper(), "count": len(suggestions)}


@router.post("/ngram", summary="N-gram re-ranked fingerspelling suggestions")
async def ngram_correct(req: NgramRequest):
    NGRAM_SUGGEST_COUNTER.inc()
    if not req.letters:
        return {"suggestions": [], "input": "", "count": 0}
    suggestions = ngram_suggest(req.letters, n=req.n, cutoff=req.cutoff)
    return {"suggestions": suggestions, "input": "".join(req.letters).upper(), "count": len(suggestions)}
