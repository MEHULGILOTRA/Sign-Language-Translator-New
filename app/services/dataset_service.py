from __future__ import annotations

import asyncio
import sys
import uuid
from typing import Optional

_jobs: dict[str, dict] = {}


async def start_download_job() -> str:
    job_id = str(uuid.uuid4())
    script = str(
        __import__("pathlib").Path(__file__).resolve().parent.parent.parent
        / "scripts"
        / "download_dataset.py"
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable, script,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    _jobs[job_id] = {"status": "running", "process": process, "output": []}
    asyncio.create_task(_monitor_job(job_id, process))
    return job_id


async def _monitor_job(job_id: str, process: asyncio.subprocess.Process) -> None:
    lines = []
    async for line in process.stdout:
        lines.append(line.decode(errors="replace").rstrip())
    await process.wait()
    _jobs[job_id]["status"] = "done" if process.returncode == 0 else "failed"
    _jobs[job_id]["output"] = lines
    _jobs[job_id].pop("process", None)


def get_job_status(job_id: str) -> Optional[dict]:
    job = _jobs.get(job_id)
    if job is None:
        return None
    return {
        "job_id":       job_id,
        "status":       job["status"],
        "output_lines": job.get("output", [])[-20:],
    }
