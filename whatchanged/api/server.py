"""FastAPI application factory."""

from fastapi import FastAPI


def create_app() -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(
        title="WhatChanged API",
        description="Causal attribution between system snapshots",
        version="0.1.0",
    )

    from whatchanged.api.routes import router
    app.include_router(router, prefix="/api/v1")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "version": "0.1.0"}

    return app


app = create_app()
