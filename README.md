# Content Moderation Service

A backend service that classifies content (text, image, video) across three harmful-content categories — **hate speech**, **violence**, and **sexual** — and returns a risk level (`low`, `medium`, `high`) for each.

## Quick Start

```bash
# Install dependencies
uv sync

# Run the API server
uv run uvicorn moderation.api.routes:app --reload

# Run tests
uv run pytest tests/ -v
```

The Swagger UI is available at **http://127.0.0.1:8000/docs**.

## Project Structure

```
src/moderation/
├── schemas.py                  # Pydantic request/response models
├── helpers.py                  # Mock preprocessing & prediction functions
├── repository.py               # Job persistence (Repository pattern)
├── service.py                  # Business logic / service layer
├── api/
│   └── routes.py               # FastAPI endpoints (thin HTTP layer)
└── pipeline/
    ├── pipeline.py             # Orchestrator (preprocess → predict → aggregate)
    ├── preprocessors.py        # Text / Image / Video preprocessors (Strategy pattern)
    ├── models.py               # AI model wrappers & registry (Registry pattern)
    └── aggregator.py           # Score → risk level logic

tests/
├── conftest.py                 # Shared fixtures
├── test_preprocessors.py
├── test_models.py
├── test_aggregator.py
├── test_pipeline.py
└── test_api.py
```

## Design Decisions

### Layered Architecture

The codebase is split into distinct layers with clear responsibilities:

- **API layer** (`api/routes.py`) — Thin HTTP handlers. Translates between HTTP and the service layer. No business logic.
- **Service layer** (`service.py`) — Coordinates job lifecycle: creation, pipeline execution, and result retrieval.
- **Pipeline layer** (`pipeline/`) — Core domain logic: preprocessing, model inference, and aggregation.
- **Repository layer** (`repository.py`) — Abstracts job persistence behind an interface.

### Strategy Pattern — Preprocessors

Each content modality (text, image, video) has its own `Preprocessor` subclass with a uniform `process()` interface returning `list[list[int]]`. A factory function `get_preprocessor(modality)` selects the right one. Adding a new modality requires one new class and one registry entry.

### Registry Pattern — AI Models

Each harmful-content category is a `ContentModel` subclass. A `ModelRegistry` holds active models and runs them all concurrently via `asyncio.gather`. To add a new category, create a subclass and register it — no existing code changes.

### Repository Pattern — Job Persistence

`JobRepository` is an abstract interface with `save`, `get`, and `update` methods. The included `InMemoryJobRepository` is suitable for development. To switch to Redis, PostgreSQL, etc., implement a new subclass and swap it at startup.

### Async Job Pattern — API Design

Content moderation (especially for images and videos) can take significant time. Instead of blocking the HTTP response:

1. `POST /moderate` returns `202 Accepted` immediately with a `job_id` and `pending` status.
2. The pipeline runs as a background task.
3. `GET /moderate/{job_id}` allows the client to poll for results.

This keeps the API responsive regardless of content size or model complexity.

### Aggregation — Configurable Thresholds

Scores from each model are averaged and classified into risk levels using a `Thresholds` dataclass (default: `< 0.3` → low, `< 0.6` → medium, `≥ 0.6` → high). Thresholds are injectable, making it easy to tune per customer or environment.

## API Usage

### Submit content for moderation

```bash
curl -X POST http://localhost:8000/moderate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Example text to moderate",
    "customer": "acme",
    "modality": "text",
    "prediction_type": "policy"
  }'
```

Response (`202 Accepted`):

```json
{
  "job_id": "abc-123",
  "status": "pending",
  "customer": "acme",
  "modality": "text",
  "prediction_type": "policy"
}
```

### Poll for results

```bash
curl http://localhost:8000/moderate/abc-123
```

Response (`200 OK`, when completed):

```json
{
  "job_id": "abc-123",
  "status": "completed",
  "customer": "acme",
  "modality": "text",
  "prediction_type": "policy",
  "scores": {
    "hate_speech": {"toxicity": 0.6, "severe_toxicity": 0.2, "obscene": 0.4, "insult": 0.7, "identity_attack": 0.6, "threat": 0.5},
    "violence": {"violence": 0.3, "firearm": 0.1, "knife": 0.2},
    "sexual": {"sexual_explicit": 0.1, "adult_content": 0.05, "adult_toys": 0.02}
  },
  "policy": {
    "hate_speech": "medium",
    "violence": "low",
    "sexual": "low"
  }
}
```

## Testing

70 unit and integration tests covering:

- **Preprocessors** — factory routing, output shapes, mocked I/O
- **Models** — output schemas, value ranges, registry operations
- **Aggregator** — boundary conditions, custom thresholds, edge cases
- **Pipeline** — end-to-end with deterministic mocks, frame averaging, content resolution
- **API** — HTTP status codes, validation errors, job lifecycle

## Future Improvements

- **Webhook callbacks** — Instead of polling, allow customers to register a callback URL that receives the result when processing completes.
- **Persistent job store** — Replace the in-memory repository with Redis or PostgreSQL for durability across restarts and horizontal scaling.
- **Task queue** — Swap FastAPI `BackgroundTasks` for Celery or Arq to enable retries, rate limiting, and distributed processing across workers.
- **Customer-specific policies** — Support per-customer threshold configurations and model selections, loaded from a policy store.
- **Streaming for video** — Process video frames as they arrive rather than loading the entire file into memory, reducing latency and memory footprint.
- **Authentication & rate limiting** — Add API key / OAuth2 authentication and per-customer rate limits to protect the service.
- **Observability** — Add structured logging, OpenTelemetry tracing, and Prometheus metrics for model latency, error rates, and queue depth.
- **Model versioning** — Track which model version produced each result, enabling A/B testing and rollback.
- **Caching** — Cache results for identical content (keyed by content hash) to avoid redundant model inference.
- **Batch API** — Accept multiple content items in a single request for bulk moderation workflows.
- **Event-driven microservice architecture** — Decompose the monolith into independent services communicating via an event bus (e.g. Kafka, RabbitMQ, or AWS SNS/SQS):
  - **Ingestion Service** — Accepts requests, validates input, and publishes a `ContentSubmitted` event.
  - **Preprocessing Service** — Consumes `ContentSubmitted`, preprocesses the content by modality, and publishes `ContentPreprocessed` with the feature vectors.
  - **Model Services** (one per category) — Each listens for `ContentPreprocessed`, runs its own model independently, and publishes a `PredictionCompleted` event. This allows each model to scale, deploy, and version independently.
  - **Aggregation Service** — Collects all `PredictionCompleted` events for a given job (e.g. via an event correlation pattern), computes risk levels, and publishes `ModerationCompleted`.
  - **Notification Service** — Consumes `ModerationCompleted` and delivers results via webhook, WebSocket, or stores them for polling.

  This architecture enables independent scaling (e.g. scale the violence model separately during a spike), fault isolation (one model failing doesn't block others), and zero-downtime deployments of individual models.

- **Scaled package structure** — As the codebase grows (more models, modalities, team members), the flat module layout can be evolved into a deeper package structure where each model and preprocessor lives in its own file:

  ```
  src/moderation/
  ├── schemas/
  │   ├── enums.py              # Modality, RiskLevel, JobStatus
  │   ├── requests.py           # ModerationRequest
  │   └── responses.py          # ModerationResponse, CategoryScores, PolicyResult
  ├── api/
  │   ├── routes.py             # Thin HTTP handlers
  │   └── dependencies.py       # FastAPI Depends() wiring for service/repo
  ├── service.py
  ├── pipeline/
  │   ├── pipeline.py
  │   ├── aggregator.py
  │   ├── preprocessors/
  │   │   ├── base.py           # Abstract Preprocessor + factory
  │   │   ├── text.py           # TextPreprocessor
  │   │   ├── image.py          # ImagePreprocessor
  │   │   └── video.py          # VideoPreprocessor
  │   └── models/
  │       ├── base.py           # Abstract ContentModel + ModelRegistry
  │       ├── hate_speech.py
  │       ├── violence.py
  │       └── sexual.py
  └── infrastructure/
      ├── repository.py         # JobRepository ABC + implementations
      └── loaders.py            # File loading (extracted from helpers)
  ```

  The key principle: adding a new model or modality should mean creating a new file and one registry entry — not modifying existing code (Open-Closed Principle). This structure also enables team members to work on different models in parallel without merge conflicts.
