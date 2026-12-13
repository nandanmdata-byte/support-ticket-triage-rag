import os
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedder(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
  """Load the pretrained SentenceTransformer encoder."""
  return SentenceTransformer(model_name)


def encode_texts(
  texts: list[str],
  embedder: SentenceTransformer | None = None,
  batch_size: int = 128,
  show_progress_bar: bool = False,
  ) -> np.ndarray:
  """Encode a list of ticket strings into L2-normalized 384-dim vectors."""
  if embedder is None:
    embedder = load_embedder()

  return embedder.encode(
    texts,
    batch_size=batch_size,
    show_progress_bar=show_progress_bar,
    normalize_embeddings=True,
  )


def get_or_create_embeddings(
  train_texts: list[str],
  test_texts: list[str],
  models_dir: str = "../models",
  model_name: str = DEFAULT_MODEL_NAME,
  ) -> tuple[np.ndarray, np.ndarray]:
  """Load cached train/test .npy embeddings if present, otherwise compute and save them."""
  os.makedirs(models_dir, exist_ok=True)
  train_path = os.path.join(models_dir, "X_train_emb.npy")
  test_path = os.path.join(models_dir, "X_test_emb.npy")

  if os.path.exists(train_path) and os.path.exists(test_path):
    return np.load(train_path), np.load(test_path)

  embedder = load_embedder(model_name)
  X_train_emb = encode_texts(train_texts, embedder=embedder, show_progress_bar=True)
  X_test_emb = encode_texts(test_texts, embedder=embedder, show_progress_bar=True)

  np.save(train_path, X_train_emb)
  np.save(test_path, X_test_emb)
  return X_train_emb, X_test_emb
