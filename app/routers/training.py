from fastapi import APIRouter, HTTPException

from app.models.response_models import JobResponse, JobStatusResponse
from app.services import training_service

router = APIRouter(prefix="/train", tags=["training"])


@router.post("", response_model=JobResponse)
async def start_training() -> JobResponse:
    job_id = await training_service.start_training_job()
    return JobResponse(job_id=job_id, status="started")


@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def training_status(job_id: str) -> JobStatusResponse:
    status = training_service.get_job_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**status)
