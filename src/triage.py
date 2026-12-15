from pathlib import Path
from typing import Any
import joblib
import numpy as np

from src.embed import encode_texts


class TicketTriageEngine:
    """Predicts support queue and priority using calibrated two-signal confidence gating."""

    def __init__(
        self,
        models_dir: str | Path = "models",
        similarity_threshold: float = 0.60,
        vote_threshold: float = 0.75,
        noise_similarity_floor: float = 0.50,
        min_word_count: int = 4,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.similarity_threshold = similarity_threshold
        self.vote_threshold = vote_threshold
        self.noise_similarity_floor = noise_similarity_floor
        self.min_word_count = min_word_count

        # Load trained classifiers and reference training embeddings
        self.queue_clf = joblib.load(self.models_dir / "queue_model.joblib")
        self.priority_clf = joblib.load(self.models_dir / "priority_model.joblib")

        train_emb_path = self.models_dir / "X_train_emb.npy"
        self.train_embeddings: np.ndarray | None = (
            np.load(train_emb_path) if train_emb_path.exists() else None
        )


    def _compute_nearest_similarity(self, query_vec: np.ndarray) -> float:
        """Compute maximum cosine similarity against training vectors (L2-normalized)."""
        if self.train_embeddings is not None and len(self.train_embeddings) > 0:
            scores = np.dot(self.train_embeddings, query_vec)
            return float(np.max(scores))

        # Fallback if train_embeddings.npy is not saved separately: use kneighbors distance
        if hasattr(self.queue_clf, "kneighbors"):
            distances, _ = self.queue_clf.kneighbors(query_vec.reshape(1, -1), n_neighbors=1)
            # Cosine distance = 1 - cosine_similarity
            return float(max(0.0, 1.0 - distances[0][0]))

        return 0.0

    def _apply_routing_matrix(
        self,
        word_count: int,
        priority: str,
        queue_confidence: float,
        nearest_similarity: float,
        top_candidates: list[dict[str, Any]],
    ) -> tuple[str, str, bool]:
        """Evaluate noise guard, two-signal confidence gate, and 4-bucket Risk + Confidence matrix."""
        # 1. Pre-Inference / Out-of-Scope Noise Guard
        if word_count < self.min_word_count or nearest_similarity < self.noise_similarity_floor:
            return (
                "OUT_OF_SCOPE_OR_CLARIFY",
                f"Low signal ({word_count} words, similarity {nearest_similarity:.2f} < {self.noise_similarity_floor:.2f}); request clarification.",
                False,
            )

        # Optional multi-intent hint when top-2 queues both hold meaningful probability
        multi_intent_note = ""
        if len(top_candidates) >= 2 and top_candidates[1]["confidence"] >= 0.30:
            multi_intent_note = " [Possible multi-intent ticket]"

        is_confident = (
            nearest_similarity >= self.similarity_threshold
            and queue_confidence >= self.vote_threshold
        )
        is_high_risk = priority.strip().lower() == "high"

        # 2. 4-Bucket Risk + Confidence Routing Matrix
        if is_high_risk and is_confident:
            return (
                "DIRECT_HUMAN_ESCALATION",
                f"High priority with strong match (sim {nearest_similarity:.2f}, vote {queue_confidence:.0%}); escalated immediately.{multi_intent_note}",
                True,
            )

        if is_high_risk and not is_confident:
            return (
                "PRIORITY_TRIAGE_REVIEW",
                f"High priority with uncertain match (sim {nearest_similarity:.2f}, vote {queue_confidence:.0%}); flagged for urgent review.{multi_intent_note}",
                True,
            )

        if not is_high_risk and is_confident:
            return (
                "AUTO_RESOLVE",
                f"Routine ticket passed two-signal gate (sim {nearest_similarity:.2f} >= {self.similarity_threshold:.2f}, vote {queue_confidence:.0%} >= {self.vote_threshold:.0%}).{multi_intent_note}",
                True,
            )

        return (
            "LLM_FALLBACK",
            f"Uncertain routine match (sim {nearest_similarity:.2f} or vote {queue_confidence:.0%} below threshold); routed to RAG + LLM fallback.{multi_intent_note}",
            False,
        )

    def predict(self, subject: str = "", body: str = "") -> dict[str, Any]:
        """Classify a single ticket and return queue, priority, similarity, and routing decision."""
        clean_subject = (subject or "").strip()
        clean_body = (body or "").strip()
        combined_text = f"{clean_subject}\n{clean_body}".strip()
        word_count = len(combined_text.split())

        if not combined_text:
            return {
                "queue": "Unassigned",
                "queue_confidence": 0.0,
                "priority": "low",
                "priority_confidence": 0.0,
                "nearest_similarity": 0.0,
                "routing_decision": "OUT_OF_SCOPE_OR_CLARIFY",
                "routing_reason": "Empty ticket received; please provide a subject or description.",
                "auto_routed": False,
                "top_candidates": [],
            }

        # Encode into 384-D L2-normalized embedding
        query_vec = encode_texts([combined_text])[0]
        vec_2d = query_vec.reshape(1, -1)

        # Queue prediction & probability distribution
        queue_probs = self.queue_clf.predict_proba(vec_2d)[0]
        queue_classes = self.queue_clf.classes_
        sorted_idx = np.argsort(queue_probs)[::-1]

        top_queue = str(queue_classes[sorted_idx[0]])
        top_queue_conf = float(queue_probs[sorted_idx[0]])

        top_candidates = [
            {
                "queue": str(queue_classes[i]),
                "confidence": round(float(queue_probs[i]), 4),
            }
            for i in sorted_idx[:3]
            if queue_probs[i] > 0.0
        ]

        # Priority prediction & confidence
        priority_probs = self.priority_clf.predict_proba(vec_2d)[0]
        priority_classes = self.priority_clf.classes_
        best_prio_idx = int(np.argmax(priority_probs))
        top_priority = str(priority_classes[best_prio_idx])
        top_priority_conf = float(priority_probs[best_prio_idx])

        # Semantic similarity check
        nearest_similarity = self._compute_nearest_similarity(query_vec)

        # Calibrated routing decision
        routing_decision, routing_reason, auto_routed = self._apply_routing_matrix(
            word_count=word_count,
            priority=top_priority,
            queue_confidence=top_queue_conf,
            nearest_similarity=nearest_similarity,
            top_candidates=top_candidates,
        )

        return {
            "queue": top_queue,
            "queue_confidence": round(top_queue_conf, 4),
            "priority": top_priority,
            "priority_confidence": round(top_priority_conf, 4),
            "nearest_similarity": round(nearest_similarity, 4),
            "routing_decision": routing_decision,
            "routing_reason": routing_reason,
            "auto_routed": auto_routed,
            "top_candidates": top_candidates,
            "top_queues": top_candidates,
        }

