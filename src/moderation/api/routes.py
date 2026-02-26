"""FastAPI application and routes for the content moderation service."""

from fastapi import FastAPI, HTTPException

from moderation.pipeline.pipeline import Pipeline
from moderation.schemas import ModerationRequest, ModerationResponse

app = FastAPI(
    title="Content Moderation Service",
    description="Classify content for harmful categories and risk levels.",
    version="0.1.0",
)

pipeline = Pipeline()


@app.post("/moderate", response_model=ModerationResponse)
async def moderate(request: ModerationRequest) -> ModerationResponse:
    """Accept content and return policy classification results.

    The endpoint preprocesses the content, runs it through AI models for
    hate speech, violence, and sexual content detection, then aggregates
    the scores into per-category risk levels.
    """
    try:
        return await pipeline.run(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Internal error during moderation: {exc}",
        )
