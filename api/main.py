import csv
import io
from contextlib import asynccontextmanager
from typing import Any
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def validate_payload(payload: dict[str, Any]) -> tuple[str, str]:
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
    subject, body = validate_payload(payload)

    try:
        return app.state.engine.predict(subject=subject, body=body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@app.post("/predict-batch")
async def predict_batch_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
    """Process an uploaded CSV file with 'subject' and/or 'body' columns in bulk."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    normalized_fields = {col.strip().lower(): col for col in reader.fieldnames if col}
    if "subject" not in normalized_fields and "body" not in normalized_fields:
        raise HTTPException(
            status_code=422,
            detail="CSV must contain at least a 'subject' or 'body' column.",
        )

    subj_col = normalized_fields.get("subject")
    body_col = normalized_fields.get("body")

    results: list[dict[str, Any]] = []
    auto_count = 0
    review_count = 0

    for idx, row in enumerate(reader, start=1):
        subject = (row.get(subj_col) or "").strip() if subj_col else ""
        body = (row.get(body_col) or "").strip() if body_col else ""

        if not subject and not body:
            continue

        pred = app.state.engine.predict(subject=subject, body=body)
        if pred.get("auto_routed", False):
            auto_count += 1
        else:
            review_count += 1


        results.append({
            "row": idx,
            "subject": subject or "(No Subject)",
            "queue": pred["queue"],
            "queue_confidence": pred["queue_confidence"],
            "priority": pred["priority"],
            "priority_confidence": pred["priority_confidence"],
            "nearest_similarity": pred["nearest_similarity"],
            "routing_decision": pred["routing_decision"],
        })

    return {
        "total_processed": len(results),
        "auto_routed": auto_count,
        "human_review": review_count,
        "predictions": results,
    }
