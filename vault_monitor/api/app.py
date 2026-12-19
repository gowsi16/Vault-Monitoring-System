"""FastAPI application factory with clean coordinator lifespan management."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from .routes import create_router


def create_app(
    coordinator: VaultSystemCoordinator | None = None,
    auto_start_workers: bool = True,
) -> FastAPI:
    coord = coordinator or VaultSystemCoordinator()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if auto_start_workers:
            coord.start()
        try:
            yield
        finally:
            if auto_start_workers:
                coord.stop()

    app = FastAPI(
        title="AI-Based Vault Room Access Monitoring API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.coordinator = coord
    app.include_router(create_router(coord))
    return app
