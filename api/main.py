from contextlib import asynccontextmanager
from typing import Any
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.triage import TicketTriageEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load TicketTriageEngine once when the FastAPI server starts."""
    app.state.engine = TicketTriageEngine()
    yield


app = FastAPI(
    title="Support Ticket Triage API",
    description="Predicts support queue, priority, and similarity-gated routing decisions.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend/index.html opened in a browser to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def validate_payload(payload: dict[str, Any]) -> tuple[str, str]:
    """Extract and validate subject and body from an incoming JSON dictionary."""
    subject = str(payload.get("subject") or "").strip()
    body = str(payload.get("body") or "").strip()

    if not subject and not body:
        raise HTTPException(
            status_code=422,
            detail="Ticket must contain at least a non-empty 'subject' or 'body'.",
        )

    return subject, body


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Quick health endpoint to verify the server and models are loaded."""
    engine = getattr(app.state, "engine", None)
    return {
        "status": "ok" if engine is not None else "initializing",
        "similarity_threshold": engine.similarity_threshold if engine else None,
    }


@app.post("/predict")
def predict_endpoint(
    payload: dict[str, Any] = Body(
        ...,
        examples=[
            {
                "subject": "Billing discrepancy on latest invoice",
                "body": "Dear support team, we were charged twice for our monthly plan this week.",
            }
        ],
    )
) -> dict[str, Any]:
    """Predict queue, priority, and routing strategy for an incoming support ticket."""
    subject, body = validate_payload(payload)

    try:
        return app.state.engine.predict(subject=subject, body=body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc
