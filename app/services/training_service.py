from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

_jobs: dict[str, dict] = {}


async def start_training_job() -> str:
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "running", "stage": "extracting", "output": []}
    asyncio.create_task(_run_training(job_id))
    return job_id


async def _run_training(job_id: str) -> None:
    scripts = [
        ("extracting", PROJECT_ROOT / "scripts" / "extract_landmarks.py"),
        ("training",   PROJECT_ROOT / "scripts" / "train_model.py"),
    ]
    for stage, script in scripts:
        _jobs[job_id]["stage"] = stage
        process = await asyncio.create_subprocess_exec(
            sys.executable, str(script),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        async for line in process.stdout:
            _jobs[job_id]["output"].append(line.decode(errors="replace").rstrip())
        await process.wait()
        if process.returncode != 0:
            _jobs[job_id]["status"] = "failed"
            return
    _jobs[job_id]["status"] = "done"
    _jobs[job_id]["stage"]  = "complete"


def get_job_status(job_id: str) -> Optional[dict]:
    job = _jobs.get(job_id)
    if job is None:
        return None
    return {
        "job_id":       job_id,
        "status":       job["status"],
        "stage":        job.get("stage"),
        "output_lines": job.get("output", [])[-20:],
    }
