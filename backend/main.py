"""FastAPI application entry point."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import checkpoint_mode, find_checkpoint, router


app = FastAPI(title="Composite Damage Prediction Prototype")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = ROOT / "frontend" / "dist"


@app.get("/api/health")
async def health() -> dict[str, str | bool]:
    checkpoint = find_checkpoint()
    return {
        "status": "ok",
        "inference_ready": checkpoint is not None,
        "inference_mode": checkpoint_mode(checkpoint),
    }


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
