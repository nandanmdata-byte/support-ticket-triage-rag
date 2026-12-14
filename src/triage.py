from pathlib import Path
from typing import Any
import joblib

from src.preprocess import build_text
from src.embed import load_embedder, encode_texts

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SIMILARITY_THRESHOLD = 0.85


class TicketTriageEngine:
    """Loads saved KNN models and SentenceTransformer once for fast ticket triage."""

    def __init__(
        self,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        ) -> None:
        
        self.models_dir = Path(models_dir)
        self.similarity_threshold = similarity_threshold

        self.queue_model = joblib.load(self.models_dir / "queue_model.joblib")
        self.priority_model = joblib.load(self.models_dir / "priority_model.joblib")
        self.metadata = joblib.load(self.models_dir / "model_metadata.joblib")

        embedding_model_name = self.metadata.get("embedding_model", "all-MiniLM-L6-v2")
        self.embedder = load_embedder(embedding_model_name)

    def predict(self, subject: str | None = "", body: str | None = "") -> dict[str, Any]:
        """Preprocess, embed, and predict queue, priority, confidence, and routing decision."""
        
        clean_text = build_text(subject=subject, body=body, require_non_empty=True)

        # Shape: (1, 384) L2-normalized embedding
        vector = encode_texts([clean_text], embedder=self.embedder)

        # Parallel predictions & confidence scores
        queue_pred = str(self.queue_model.predict(vector)[0])
        queue_probs = self.queue_model.predict_proba(vector)[0]
        queue_conf = float(queue_probs.max())

        priority_pred = str(self.priority_model.predict(vector)[0])
        priority_probs = self.priority_model.predict_proba(vector)[0]
        priority_conf = float(priority_probs.max())

        # Nearest-neighbor cosine similarity (cosine_distance = 1 - cosine_similarity)
        distances, _ = self.queue_model.kneighbors(vector, n_neighbors=1)
        nearest_similarity = float(1.0 - distances[0][0])

        # Empirical 0.85 similarity gate from Notebook 03 test evaluation
        auto_route = nearest_similarity >= self.similarity_threshold
        routing_decision = "AUTO_ROUTE" if auto_route else "HUMAN_REVIEW"
        routing_reason = (
            f"High similarity ({nearest_similarity:.2f} >= {self.similarity_threshold:.2f}) to known ticket patterns."
            if auto_route
            else f"Low similarity ({nearest_similarity:.2f} < {self.similarity_threshold:.2f}); flagged for review / RAG fallback."
        )

        # Top-3 queue probabilities for UI visibility
        queue_classes = self.queue_model.classes_
        top_queues = [
            {"queue": str(cls), "confidence": round(float(prob), 4)}
            for cls, prob in sorted(zip(queue_classes, queue_probs), key=lambda x: x[1], reverse=True)[:3]
        ]

        return {
            "clean_text": clean_text,
            "queue": queue_pred,
            "queue_confidence": round(queue_conf, 4),
            "top_queues": top_queues,
            "priority": priority_pred,
            "priority_confidence": round(priority_conf, 4),
            "nearest_similarity": round(nearest_similarity, 4),
            "routing_decision": routing_decision,
            "routing_reason": routing_reason,
        }
