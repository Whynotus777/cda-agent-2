"""FastAPI server for the CDA Autonomous RL Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from cda_studio.runner import DEFAULT_BENCHMARK, run_default_benchmark, run_studio_optimization

ROOT = Path(__file__).resolve().parent.parent
STUDIO_DIST = ROOT / "apps" / "studio" / "dist"

app = FastAPI(
    title="CDA Autonomous RL Studio",
    description="Judge-ready API wrapping the offline surrogate PPA RL environment and seeded benchmark.",
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_DEFAULT_CACHE: Optional[Dict] = None


class WeightSpec(BaseModel):
    area: float = Field(default=DEFAULT_BENCHMARK["weights"]["area"], ge=0.0)
    power: float = Field(default=DEFAULT_BENCHMARK["weights"]["power"], ge=0.0)
    delay: float = Field(default=DEFAULT_BENCHMARK["weights"]["delay"], ge=0.0)


class RunRequest(BaseModel):
    seed: int = Field(default=42, ge=0, le=1_000_000)
    episodes: int = Field(default=30, ge=1, le=80)
    eval_episodes: int = Field(default=8, ge=1, le=16)
    max_steps: int = Field(default=24, ge=4, le=48)
    weights: WeightSpec = Field(default_factory=WeightSpec)
    area: Optional[float] = Field(default=None, ge=0.0)
    power: Optional[float] = Field(default=None, ge=0.0)
    delay: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("weights", mode="before")
    @classmethod
    def _coerce_weights(cls, value):
        if value is None:
            return WeightSpec()
        return value

    def resolved_weights(self) -> Dict[str, float]:
        weights = {
            "area": float(self.weights.area),
            "power": float(self.weights.power),
            "delay": float(self.weights.delay),
        }
        if self.area is not None:
            weights["area"] = float(self.area)
        if self.power is not None:
            weights["power"] = float(self.power)
        if self.delay is not None:
            weights["delay"] = float(self.delay)
        return weights


@app.get("/api/health")
def health() -> Dict:
    return {
        "status": "ok",
        "service": "cda-rl-studio",
        "environment": "offline_surrogate_ppa",
        "benchmark": DEFAULT_BENCHMARK,
    }


@app.get("/api/benchmarks/default")
def default_benchmark() -> Dict:
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = run_default_benchmark()
    payload = dict(_DEFAULT_CACHE)
    payload["cached"] = True
    return payload


@app.post("/api/run")
def run_optimization(request: RunRequest) -> Dict:
    try:
        result = run_studio_optimization(
            seed=request.seed,
            episodes=request.episodes,
            eval_episodes=request.eval_episodes,
            max_steps=request.max_steps,
            weights=request.resolved_weights(),
        )
    except Exception as exc:  # pragma: no cover - defensive API boundary
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    result["cached"] = False
    result["verified_seed42"] = (
        request.seed == 42
        and request.episodes == 30
        and request.eval_episodes == 8
        and request.max_steps == 24
        and request.resolved_weights() == DEFAULT_BENCHMARK["weights"]
    )
    return result


def _mount_studio_ui() -> None:
    if not STUDIO_DIST.exists():
        return
    assets = STUDIO_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="studio-assets")

    @app.get("/")
    def studio_index():
        index = STUDIO_DIST / "index.html"
        if not index.exists():
            raise HTTPException(status_code=404, detail="Studio UI is not built")
        return FileResponse(index)


_mount_studio_ui()


def main() -> None:
    import uvicorn

    uvicorn.run("cda_studio.server:app", host="0.0.0.0", port=8787, reload=False)


if __name__ == "__main__":
    main()
