"""REST API routes for WhatChanged."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


class CompareRequest(BaseModel):
    before: dict[str, list[float]]
    after: dict[str, list[float]]
    context: str | None = None
    algorithm: str = "pc"
    alpha: float = 0.05
    threshold: float = 0.1


class CompareResponse(BaseModel):
    breaks: list[dict]
    metric_changes: list[dict]
    attributions: list[dict]
    ranking: list[dict]
    summary: dict


@router.post("/compare", response_model=CompareResponse)
async def compare(request: CompareRequest) -> CompareResponse:
    """Compare two metric snapshots and return causal attribution."""
    from whatchanged.data.loader import Snapshot
    from whatchanged.attribution.engine import run_attribution
    from whatchanged.config import DiscoveryAlgorithm

    try:
        before = Snapshot(metrics=request.before, context=request.context)
        after = Snapshot(metrics=request.after, context=request.context)
        algo = DiscoveryAlgorithm(request.algorithm)

        report = run_attribution(
            before, after,
            algorithm=algo,
            alpha=request.alpha,
            strength_threshold=request.threshold,
            min_samples=5,
        )

        data = report.to_dict()
        return CompareResponse(
            breaks=data["breaks"].get("added", []) + data["breaks"].get("removed", []),
            metric_changes=data["metric_changes"],
            attributions=data["attributions"],
            ranking=data["ranking"],
            summary=data["summary"],
        )

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/providers")
async def list_providers() -> dict:
    """List available LLM providers."""
    from whatchanged.config import get_settings
    settings = get_settings()
    return {
        "current_provider": settings.llm_provider.value,
        "current_model": settings.resolved_model,
    }
