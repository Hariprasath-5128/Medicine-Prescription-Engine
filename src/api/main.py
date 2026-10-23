"""FastAPI backend for the Medicine Prescription Engine.

    uvicorn src.api.main:app --reload --port 8000

Endpoints
    GET  /health              readiness of each component, QA model included
    POST /recommend           full pipeline: symptoms -> drugs + citations
    POST /chat                the same, streamed NDJSON for the chat UI
    POST /upload              extract text from a PDF or text note, in memory
    POST /evidence            retrieval only, for inspecting the corpus
    GET  /evidence/{chunk_id} one chunk with its full provenance
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rag.pipeline import PrescriptionPipeline, classify_input  # noqa: E402
from src.rag.retriever import EvidenceRetriever  # noqa: E402

with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
    CFG = yaml.safe_load(fh)

app = FastAPI(
    title="Medicine Prescription Engine",
    description="Evidence-grounded medication decision support. Not a prescriber.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# Populated lazily so the server starts even when the recommender is untrained.
_pipeline: PrescriptionPipeline | None = None
_retriever: EvidenceRetriever | None = None


def get_retriever() -> EvidenceRetriever:
    global _retriever
    if _retriever is None:
        _retriever = EvidenceRetriever(CFG)
    return _retriever


def get_pipeline() -> PrescriptionPipeline:
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = PrescriptionPipeline(CFG)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"{exc} Train it with scripts/03_train_recommender.py",
            ) from exc
    return _pipeline


class RecommendRequest(BaseModel):
    text: str = Field(..., min_length=3, description="symptom description")
    top_k_drugs: int = Field(5, ge=1, le=20)
    # Off by default: generation adds seconds to a call that is otherwise
    # sub-second, and /recommend is the endpoint scripts poll.
    explain: bool = Field(False, description="add QDoRA prose to the response")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    """assistant-ui posts the whole thread; only the last user turn is used."""

    messages: list[ChatMessage]


# A symptom description shorter than this cannot be classified - the encoder
# has nothing to read. `/recommend` rejects it (it is a programmatic endpoint,
# and a caller passing junk wants to know); `/chat` asks for more instead.
MIN_SYMPTOM_CHARS = 3

SHORT_INPUT_REPLY = (
    "Could you describe the symptoms in a bit more detail? Something like "
    "\"persistent dry cough for three weeks, worse at night\" gives the "
    "recommender enough to work with - what the problem is, how long it has "
    "gone on, and anything that makes it better or worse."
)

GREETING_REPLY = (
    "Hello. Describe the symptoms you want assessed and I will identify a "
    "likely condition, list the medications associated with it in "
    "patient-reported data, and cite the evidence behind it.\n\n"
    "The more you give me - what the problem is, how long it has gone on, what "
    "makes it better or worse - the better the classifier does."
)

ACK_REPLY = (
    "Anytime. Describe another set of symptoms whenever you want them "
    "assessed."
)

# Sent when the model judges a message not to be about health. Phrased as a
# question rather than a refusal on purpose: the gate is ~95% accurate, and its
# errors land on terse or misspelled real symptoms ("feverr and coughin"). A
# wrong refusal then costs one extra turn instead of dismissing a patient
# description.
UNCLEAR_REPLY = (
    "I could not tell whether that describes symptoms.\n\n"
    "If it does, give me a little more - what you are feeling, where, how long "
    "it has gone on, and anything that makes it better or worse - and I will "
    "run it properly.\n\n"
    "If you were asking something else: I only assess symptom descriptions, so "
    "that is the one thing I can help with."
)

META_REPLY = (
    "I am a research decision-support tool, not a clinician.\n\n"
    "Given a symptom description I run a classifier trained on 95,456 patient "
    "reviews to name a likely condition, rank the medications associated with "
    "that condition in the same data, and retrieve supporting passages from an "
    "indexed corpus of MedlinePlus and NIH material - each with a link back to "
    "its source so you can check it.\n\n"
    "What I do not do is prescribe. There is no dose, route, frequency, "
    "duration, contraindication or interaction check anywhere in the output, "
    "and the medication ranking reflects what patients wrote reviews about, "
    "not what is clinically indicated. Everything here needs a qualified "
    "clinician before it goes near a patient.\n\n"
    "Describe some symptoms and I will show you what that looks like."
)


class EvidenceRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(5, ge=1, le=20)
    max_distance: float | None = Field(None, ge=0.0, le=2.0)


@app.get("/health")
def health() -> dict:
    chroma = ROOT / CFG["paths"]["chroma"]
    model_dir = ROOT / CFG["recommender"]["output_dir"]
    status = {
        "status": "ok",
        "evidence_db": chroma.exists(),
        "recommender_trained": (model_dir / "pytorch_model.bin").exists(),
    }
    if chroma.exists():
        try:
            status["chunks"] = get_retriever().collection.count()
        except Exception as exc:  # index present but unreadable
            status["evidence_db"] = False
            status["error"] = str(exc)

    # Reported, never required: an unavailable QA model means answers fall back
    # to the template renderer, which is a degraded answer, not a broken one.
    from src.models.qa import MedicalQA

    try:
        status["qa_model"] = MedicalQA(CFG).status().to_dict()
    except Exception as exc:
        status["qa_model"] = {"ready": False,
                              "detail": f"{type(exc).__name__}: {exc}"}
    return status


@app.post("/recommend")
def recommend(req: RecommendRequest) -> dict:
    return get_pipeline().run(
        req.text, top_k_drugs=req.top_k_drugs, explain=req.explain
    ).to_dict()


@app.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    """Conversational wrapper over the pipeline, streamed for the chat UI.

    Streams newline-delimited JSON: `{"type": "text", ...}` chunks build the
    visible answer, then a single `{"type": "data", ...}` frame carries the
    structured recommendation so the UI can render evidence cards and
    citations rather than re-parsing prose.
    """
    user_turns = [m for m in req.messages if m.role == "user"]
    if not user_turns:
        # A genuine client bug: a chat request with nothing to answer.
        raise HTTPException(status_code=400, detail="no user message in thread")
    text = user_turns[-1].content.strip()

    # Answer conversation conversationally, and - the point - emit NO data
    # frame, so the UI offers no report and stores no recommendation. A
    # greeting must not produce a diagnosis at 5.8% confidence.
    kind = classify_input(text)
    if kind == "symptom":
        # The word list only catches what someone thought to enumerate. It
        # scored 14/22 on a mixed set where the model scored 21/22, missing
        # "okok", "2+2", "how do I cook rice" - each of which the recommender
        # would otherwise label as a condition. So ask the medical model that
        # is already loaded (~0.3 s, a few tokens).
        try:
            pipeline = get_pipeline()
            if pipeline.qa.available() and \
                    pipeline.qa.is_health_related(text) is False:
                kind = "unclear"
        except HTTPException:
            raise
        except Exception as exc:  # never let the gate break the answer
            print(f"[gate] triage skipped: {type(exc).__name__}: {exc}")

    if kind != "symptom":
        reply = {"greeting": GREETING_REPLY, "ack": ACK_REPLY,
                 "meta": META_REPLY, "short": SHORT_INPUT_REPLY,
                 "unclear": UNCLEAR_REPLY}[kind]

        def conversational():
            yield json.dumps({"type": "text", "text": reply}) + "\n"

        return StreamingResponse(conversational(),
                                 media_type="application/x-ndjson")


    def stream():
        try:
            pipeline = get_pipeline()
        except HTTPException as exc:
            yield json.dumps({"type": "text", "text": str(exc.detail)}) + "\n"
            return
        except Exception as exc:  # a broken checkpoint, a CUDA failure
            yield json.dumps({"type": "text",
                              "text": f"Error loading the pipeline: {exc}"}) + "\n"
            return

        try:
            # The pipeline decides the frame order; the QDoRA prose arrives
            # token by token, the deterministic blocks in one piece each.
            for kind, payload in pipeline.stream(text):
                if kind == "text":
                    yield json.dumps({"type": "text", "text": payload}) + "\n"
                else:
                    yield json.dumps({"type": "data",
                                      "payload": payload.to_dict()}) + "\n"
        except Exception as exc:  # surface the failure in the thread
            yield json.dumps({"type": "text", "text": f"\nError: {exc}"}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")



# Uploads are held in memory and never written to disk: these are patient
# notes, and the pipeline only needs the text.
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".json"}


def _extract_pdf(raw: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - dependency is in requirements
        raise HTTPException(
            status_code=503,
            detail="PDF support needs pypdf: pip install pypdf",
        )

    import io

    try:
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"could not read PDF: {exc}")


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    """Extract plain text from an uploaded note so it can seed a prescription.

    Accepts .txt/.md/.csv/.json and .pdf. Returns the text rather than a
    recommendation, so the caller can review and edit before running the
    pipeline - a scanned PDF often extracts badly, and silently prescribing
    from garbled text would be worse than showing it.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="empty file")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"file is {len(raw) / 1e6:.1f} MB; limit is "
                   f"{MAX_UPLOAD_BYTES / 1e6:.0f} MB",
        )

    name = (file.filename or "upload").lower()
    suffix = Path(name).suffix

    if suffix == ".pdf":
        text = _extract_pdf(raw)
    elif suffix in TEXT_SUFFIXES or not suffix:
        text = raw.decode("utf-8", errors="replace")
    else:
        raise HTTPException(
            status_code=415,
            detail=f"unsupported type '{suffix}'. Use PDF or a text file.",
        )

    text = " ".join(text.split())
    if len(text) < 10:
        raise HTTPException(
            status_code=422,
            detail="almost no text extracted - the PDF may be a scan, which "
                   "needs OCR. Paste the notes manually instead.",
        )

    return {
        "filename": file.filename,
        "characters": len(text),
        "words": len(text.split()),
        "text": text,
    }


@app.post("/evidence")
def evidence(req: EvidenceRequest) -> dict:
    result = get_retriever().retrieve(req.query, req.top_k, req.max_distance)
    return {
        "query": result.query,
        "grounded": result.is_grounded,
        "filtered_all": result.filtered_all,
        "evidence": [e.to_dict() for e in result.evidence],
    }


@app.get("/evidence/{chunk_id}")
def get_chunk(chunk_id: str) -> dict:
    col = get_retriever().collection
    got = col.get(ids=[chunk_id], include=["documents", "metadatas"])
    if not got["ids"]:
        raise HTTPException(status_code=404, detail=f"no chunk {chunk_id}")
    return {
        "chunk_id": chunk_id,
        "text": got["documents"][0],
        "metadata": got["metadatas"][0],
    }


@app.get("/")
def root() -> dict:
    return {
        "service": "Medicine Prescription Engine",
        "docs": "/docs",
        "disclaimer": CFG["safety"]["disclaimer"].strip(),
    }
