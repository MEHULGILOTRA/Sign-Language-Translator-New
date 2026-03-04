from fastapi import APIRouter, HTTPException

from app.models.response_models import JobResponse, JobStatusResponse
from app.services import dataset_service

router = APIRouter(prefix="/dataset", tags=["dataset"])


@router.post("/download", response_model=JobResponse)
async def start_download() -> JobResponse:
    job_id = await dataset_service.start_download_job()
    return JobResponse(job_id=job_id, status="started")


@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def download_status(job_id: str) -> JobStatusResponse:
    status = dataset_service.get_job_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**status)
