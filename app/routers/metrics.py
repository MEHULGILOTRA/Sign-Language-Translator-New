from fastapi import APIRouter
from fastapi.responses import Response

from app.services.metrics_service import METRICS_CONTENT_TYPE, get_metrics_text

router = APIRouter(tags=["observability"])


@router.get("/metrics", summary="Prometheus metrics", response_class=Response, include_in_schema=True)
async def prometheus_metrics():
    return Response(content=get_metrics_text(), media_type=METRICS_CONTENT_TYPE)
