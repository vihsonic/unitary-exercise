"""Job persistence layer — Repository pattern.

Provides an abstract ``JobRepository`` interface and a concrete in-memory
implementation.  To switch to a different store (Redis, PostgreSQL, etc.)
create a new subclass and swap it at application startup.
"""

from abc import ABC, abstractmethod

from moderation.schemas import ModerationResponse


class JobRepository(ABC):
    """Abstract interface for persisting moderation jobs."""

    @abstractmethod
    async def save(self, job_id: str, job: ModerationResponse) -> None:
        """Persist a new or updated job."""

    @abstractmethod
    async def get(self, job_id: str) -> ModerationResponse | None:
        """Retrieve a job by ID, or ``None`` if not found."""

    @abstractmethod
    async def update(self, job_id: str, job: ModerationResponse) -> None:
        """Update an existing job.

        Raises ``KeyError`` if the job does not exist.
        """


class InMemoryJobRepository(JobRepository):
    """In-memory job store backed by a plain dictionary.

    Suitable for development and testing.  Not safe across multiple
    processes and has no persistence beyond the lifetime of the app.
    """

    def __init__(self) -> None:
        self._store: dict[str, ModerationResponse] = {}

    async def save(self, job_id: str, job: ModerationResponse) -> None:
        self._store[job_id] = job

    async def get(self, job_id: str) -> ModerationResponse | None:
        return self._store.get(job_id)

    async def update(self, job_id: str, job: ModerationResponse) -> None:
        if job_id not in self._store:
            raise KeyError(f"Job {job_id!r} not found")
        self._store[job_id] = job
