from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from gensim.models import KeyedVectors
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("w2v_api")

MODEL_PATH = Path("models/word_vectors.kv")

app = FastAPI(title="Gensim Word2Vec API", version="0.1.0")

class NearestRequest(BaseModel):
    word: str
    topn: int = 5
kv: KeyedVectors | None = None

from pathlib import Path
import logging

logger = logging.getLogger("w2v_api")
logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "word_vectors.kv"

logger.info("BASE_DIR: %s", BASE_DIR)
logger.info("MODEL_PATH (str): %s", str(MODEL_PATH))
logger.info("MODEL_PATH exists? %s", MODEL_PATH.exists())
logger.info("MODEL_PATH is_file? %s", MODEL_PATH.is_file())
logger.info("CWD: %s", Path.cwd())


@app.on_event("startup")
def load_model():
    global kv
    logger.info("starting up - loading model")
    if not MODEL_PATH.exists():
        logger.error("Model not found at %s", MODEL_PATH)
        raise RuntimeError(f"Model file not found: {MODEL_PATH.resolve()}")
    kv = KeyedVectors.load(str(MODEL_PATH))
    logger.info("Model loaded. Vocab size: %d", len(kv.index_to_key))

@app.get("/health")
def health():
    return {"status": "OK"}

@app.post("/nearest")
def nearest(req: NearestRequest):
    global kv
    if kv is None:
        raise HTTPException(status_code=503, detail="Model Not Loaded")
    word = req.word
    if word not in kv:
        raise HTTPException(status_code=404, detail=f"Word '{word}' not in vocab")
    neighbors = kv.most_similar(word, topn=req.topn)

    return {"word": word, "neighbors": [[w, float(score)] for w, score in neighbors]}