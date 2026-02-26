"""FastAPI application and routes for the content moderation service."""

from fastapi import BackgroundTasks, FastAPI, HTTPException

from moderation.pipeline.pipeline import Pipeline
from moderation.repository import InMemoryJobRepository
from moderation.schemas import ModerationRequest, ModerationResponse
from moderation.service import ModerationService

app = FastAPI(
    title="Content Moderation Service",
    description="Classify content for harmful categories and risk levels.",
    version="0.1.0",
)

# Wiring: swap InMemoryJobRepository for another implementation to change
# the persistence backend.
service = ModerationService(
    pipeline=Pipeline(),
    repository=InMemoryJobRepository(),
)


@app.post("/moderate", response_model=ModerationResponse, status_code=202)
async def moderate(
    request: ModerationRequest,
    background_tasks: BackgroundTasks,
) -> ModerationResponse:
    """Accept content and queue it for moderation.

    Returns immediately with a job ID and ``pending`` status.  Use
    ``GET /moderate/{job_id}`` to poll for results.
    """
    job = await service.submit(request)
    background_tasks.add_task(service.process, job.job_id, request)
    return job


@app.get("/moderate/{job_id}", response_model=ModerationResponse)
async def get_result(job_id: str) -> ModerationResponse:
    """Poll for the result of a moderation job."""
    job = await service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
