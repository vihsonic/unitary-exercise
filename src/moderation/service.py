"""Moderation service — business logic layer.

Sits between the API routes and the pipeline / repository, coordinating
job creation, pipeline execution, and result retrieval.
"""

import uuid

from moderation.pipeline.pipeline import Pipeline
from moderation.repository import JobRepository
from moderation.schemas import (
    JobStatus,
    ModerationRequest,
    ModerationResponse,
)


class ModerationService:
    """Orchestrates moderation jobs.

    Parameters
    ----------
    pipeline:
        The moderation pipeline that performs the actual classification.
    repository:
        The persistence layer used to store and retrieve jobs.
    """

    def __init__(self, pipeline: Pipeline, repository: JobRepository) -> None:
        self._pipeline = pipeline
        self._repository = repository

    async def submit(self, request: ModerationRequest) -> ModerationResponse:
        """Create a new moderation job and return it in *pending* state."""
        job_id = str(uuid.uuid4())
        job = ModerationResponse(
            job_id=job_id,
            status=JobStatus.PENDING,
            customer=request.customer,
            modality=request.modality,
            prediction_type=request.prediction_type,
        )
        await self._repository.save(job_id, job)
        return job

    async def process(self, job_id: str, request: ModerationRequest) -> None:
        """Run the pipeline for a previously submitted job.

        On success the job is marked *completed*; on failure it is marked
        *failed* with an error message.  Intended to be called from a
        background task.
        """
        job = await self._repository.get(job_id)
        if job is None:
            return

        try:
            result = await self._pipeline.run(request)
            updated = job.model_copy(
                update={
                    "scores": result.scores,
                    "policy": result.policy,
                    "status": JobStatus.COMPLETED,
                }
            )
        except Exception as exc:
            updated = job.model_copy(
                update={
                    "status": JobStatus.FAILED,
                    "error": str(exc),
                }
            )

        await self._repository.update(job_id, updated)

    async def get_job(self, job_id: str) -> ModerationResponse | None:
        """Retrieve a job by its ID, or ``None`` if not found."""
        return await self._repository.get(job_id)
