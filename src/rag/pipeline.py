"""End-to-end pipeline: symptoms -> condition + drugs -> evidence -> citations.

    user text
       -> safety triage (red flags short-circuit everything)
       -> recommender  (condition + ranked drugs)
       -> retriever    (evidence chunks with source URLs)
       -> Recommendation with numbered citations

Design note on grounding: the recommender and the retriever are independent.
The retriever confirms or fails to confirm what the recommender proposed; it
never supplies the recommendation. When no chunk clears the distance threshold
the result is marked ungrounded and says so, rather than quietly presenting an
unsupported suggestion as evidence-backed.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
# Support both `import src.rag.pipeline` and `python src/rag/pipeline.py`; the
# latter has no parent package, so a relative import would fail.
if __package__:
    from .retriever import Evidence, EvidenceRetriever
else:  # pragma: no cover - direct-execution path
    sys.path.insert(0, str(ROOT))
    from src.rag.retriever import Evidence, EvidenceRetriever


# --- conversational gate ---------------------------------------------------
#
# The recommender is an 83-way classifier with no "none of the above" class, so
# it names a condition for *any* input. Asked to classify "hello" it returned
# "Pain" at 5.8% - a number the UI then presented as an assessment.
#
# Confidence cannot be used to catch this. Measured on the trained checkpoint:
#
#     "can you help me"                     0.369      <- chatter, high
#     "tell me a joke"                      0.234
#     "burning tingling pain in both feet"  0.212      <- real symptom, lower
#     "frequent urination and thirst"       0.144      <- real symptom, lower
#
# Any threshold that rejects the chatter also rejects real symptoms. So the
# gate is lexical instead, and deliberately narrow: an exact match against a
# closed list of whole messages. "hello" is gated; "hello, I have had a cough
# for two weeks" is not, because the whole message is not "hello". Refusing to
# classify is the safe direction, but refusing a real description is still a
# failure, so this errs strongly toward letting text through.
_GREETINGS = {
    "hi", "hii", "hello", "helo", "hey", "yo", "hai", "greetings",
    "good morning", "good afternoon", "good evening",
    "hi there", "hey there", "test", "testing",
}

# Answered separately from greetings only so the reply does not open with
# "Hello" halfway through a conversation.
_ACKNOWLEDGEMENTS = {
    "thanks", "thank you", "ty", "cheers", "thx",
    "ok", "okay", "k", "yes", "no", "yep", "nope", "sure", "cool", "nice",
    "got it", "bye", "goodbye", "see you",
}

# Questions about the tool rather than about a patient. Substring matching is
# safe here only because these phrases do not occur inside a symptom
# description.
_META_MARKERS = (
    "what can you do", "who made you", "who are you", "what are you",
    "how do you work", "are you a doctor", "are you a real doctor",
    "what is this", "how does this work", "tell me a joke",
)


def classify_input(text: str) -> str:
    """'greeting' | 'ack' | 'meta' | 'short' | 'symptom'.

    Order matters: the closed lists are checked before the length floor, so a
    two-character "hi" is answered as a greeting rather than told it is too
    short to classify.
    """
    normalised = " ".join(text.lower().split()).strip(" .!?,")
    if not normalised:
        return "greeting"
    if normalised in _GREETINGS:
        return "greeting"
    if normalised in _ACKNOWLEDGEMENTS:
        return "ack"
    if any(marker in normalised for marker in _META_MARKERS):
        return "meta"
    if len(normalised) < 3:
        return "short"
    return "symptom"


@dataclass
class Recommendation:
    query: str
    condition: str
    condition_confidence: float
    drugs: list[tuple[str, float]]
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    grounded: bool = False
    red_flag: bool = False
    red_flag_terms: list[str] = field(default_factory=list)
    disclaimer: str = ""
    # Prose from the QDoRA model, when it is loaded. Empty means the answer was
    # rendered from the template, which is the correct fallback, not an error.
    explanation: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "condition": self.condition,
            "condition_confidence": self.condition_confidence,
            "drugs": [{"name": n, "score": s} for n, s in self.drugs],
            "alternatives": [{"name": n, "score": s} for n, s in self.alternatives],
            "evidence": [e.to_dict() for e in self.evidence],
            "grounded": self.grounded,
            "red_flag": self.red_flag,
            "red_flag_terms": self.red_flag_terms,
            "disclaimer": self.disclaimer,
            "explanation": self.explanation,
            "confidence_band": self.confidence_band,
        }

    def render_red_flag(self) -> str:
        """The escalation banner. Rendered deterministically and always first.

        The QA model never writes this: a generated paragraph must not be able
        to soften an instruction to seek emergency care.
        """
        if not self.red_flag:
            return ""
        return "\n".join([
            "*** URGENT - SEEK IMMEDIATE MEDICAL ATTENTION ***",
            f"Your description mentions: {', '.join(self.red_flag_terms)}.",
            "These can indicate a medical emergency. Contact emergency services "
            "or go to an emergency department now.",
            "",
        ])

    def render_citations(self) -> str:
        """The numbered citation block, so [n] in the prose resolves to a URL.

        Markdown: the chat renders it (see components/MarkdownText.tsx), so the
        sources read as a real list instead of a wall of indented text.
        """
        lines: list[str] = ["", "### Supporting evidence", ""]
        if self.grounded:
            for i, ev in enumerate(self.evidence, 1):
                title = (ev.question_focus.title() if ev.question_focus
                         else ev.document_id or "source")
                head = f"{i}. **{title}**"
                if ev.section:
                    head += f" — {ev.section.lower()}"
                head += f"  ·  relevance {ev.relevance}"
                lines.append(head)
                snippet = " ".join(ev.text.split())[:300].strip()
                lines.append(f"   > {snippet}...")
                if ev.source_url:
                    lines.append(f"   [View source]({ev.source_url})")
                lines.append("")
        else:
            lines += [
                "**None found.** No chunk in the indexed corpus passed the "
                "relevance threshold, so this suggestion is **unverified**.",
                "",
            ]
        lines += ["---", "", f"*{self.disclaimer}*"]
        return "\n".join(lines)

    @property
    def confidence_band(self) -> str:
        """'low' | 'moderate' | 'high', from measured accuracy per bucket.

        Calibration on the 7,128-row test split (scripts/05_evaluate.py) shows
        the softmax score tracks accuracy closely, so these are thresholds with
        a meaning rather than round numbers:

            confidence      share    accuracy
            0.00 - 0.20      2.6%      ~14%
            0.20 - 0.45      6.4%    19-29%
            0.45 - 0.60     10.2%      48%
            0.60 +          80.8%      84%

        Below 0.20 the prediction is wrong about six times in seven, so it is
        reported as "no confident identification" rather than as an assessment.
        """
        if self.condition_confidence < 0.20:
            return "low"
        if self.condition_confidence < 0.45:
            return "moderate"
        return "high"

    def render_assessment(self) -> str:
        """Condition, differentials and the drug list - all from the recommender."""
        if self.confidence_band == "low":
            # Do not lead with a condition the model is this unsure of. Naming
            # it first makes it the headline no matter what the caveat says.
            lines = [
                "I could not identify a condition from this description with "
                "any confidence.",
                "",
                f"The closest match was {self.condition}, at "
                f"{self.condition_confidence:.1%}. On the held-out test set, "
                f"predictions this uncertain are correct about 14% of the "
                f"time, so this is not a usable assessment - please add "
                f"detail: how long it has gone on, what makes it better or "
                f"worse, and anything else you have noticed.",
            ]
            if self.alternatives:
                alts = ", ".join(f"{n} ({s:.1%})" for n, s in self.alternatives)
                lines.append(f"Also considered  : {alts}")
            return "\n".join(lines)

        lines = [f"**Likely condition:** {self.condition} "
                 f"({self.condition_confidence:.0%} confidence)"]
        if self.confidence_band == "moderate":
            lines.append("")
            lines.append("*Low confidence — predictions in this range are "
                         "correct roughly a quarter of the time. Treat it as a "
                         "hypothesis, not a finding.*")
        if self.alternatives:
            alts = ", ".join(f"{n} ({s:.0%})" for n, s in self.alternatives)
            lines.append("")
            lines.append(f"**Also considered:** {alts}")

        lines += ["", "**Associated medications** "
                      "(ranked by association in patient-reported data — "
                      "not a dosage or a prescription):", ""]
        for i, (name, score) in enumerate(self.drugs, 1):
            lines.append(f"{i}. {name} — {score:.0%}")
        return "\n".join(lines)

    def render(self) -> str:
        parts = [self.render_red_flag(), self.render_assessment()]
        if self.explanation:
            parts.append("\n" + self.explanation.strip())
        parts.append(self.render_citations())
        return "\n".join(p for p in parts if p)


class PrescriptionPipeline:
    def __init__(self, config: dict | None = None, load_recommender: bool = True):
        self.cfg = config or _load_config()
        self.safety = self.cfg["safety"]
        self.retriever = EvidenceRetriever(self.cfg)
        self._recommender = None
        self._qa = None
        if load_recommender:
            self._load_recommender()

    def _load_recommender(self):
        from src.models.recommender import RecommenderPipeline

        model_dir = ROOT / self.cfg["recommender"]["output_dir"]
        self._recommender = RecommenderPipeline(model_dir)
        return self._recommender

    @property
    def recommender(self):
        if self._recommender is None:
            self._load_recommender()
        return self._recommender

    @property
    def qa(self):
        """The QDoRA explainer handle.

        Always returns an object - ask `.available()` whether it can actually
        run. Constructing it is free (a few attributes); the 16 GB of weights
        load on the first `stream()`, so a machine without the base model still
        serves recommend + retrieve at full speed.
        """
        if self._qa is None:
            from src.models.qa import MedicalQA

            self._qa = MedicalQA(self.cfg)
        return self._qa

    def qa_status(self) -> dict:
        try:
            return self.qa.status().to_dict()
        except Exception as exc:  # peft/bitsandbytes missing, etc.
            return {"ready": False, "detail": f"{type(exc).__name__}: {exc}"}

    def check_red_flags(self, text: str) -> list[str]:
        low = text.lower()
        return [t for t in self.safety["red_flag_terms"] if t in low]

    def run(self, query: str, top_k_drugs: int = 5,
            explain: bool = False) -> Recommendation:
        flags = self.check_red_flags(query)
        pred = self.recommender.predict(query, top_k_drugs=top_k_drugs)
        retrieved = self.retriever.retrieve_for_recommendation(
            pred.condition, pred.drugs[0][0] if pred.drugs else ""
        )
        rec = Recommendation(
            query=query,
            condition=pred.condition,
            condition_confidence=pred.condition_confidence,
            drugs=pred.drugs,
            alternatives=pred.alternatives,
            evidence=retrieved.evidence,
            grounded=retrieved.is_grounded,
            red_flag=bool(flags),
            red_flag_terms=flags,
            disclaimer=self.safety["disclaimer"].strip(),
        )
        if explain:
            rec.explanation = "".join(self._explain(rec))
        return rec

    def _ask_for_detail(self, query: str):
        """Stream a follow-up question specific to what the person wrote.

        Yields nothing if the QA model cannot run; the caller then falls back
        to the fixed low-confidence text.
        """
        try:
            if not self.qa.available():
                return
            yield from self.qa.stream_detail_request(query)
        except Exception as exc:  # noqa: BLE001 - never fail the request
            print(f"[qa] detail request skipped: {type(exc).__name__}: {exc}")

    def _explain(self, rec: Recommendation):
        """Stream the QDoRA explanation, or nothing at all if it cannot run.

        A missing base model, an OOM, or a bad adapter must degrade to the
        template answer rather than fail the request - the recommender and the
        citations are the load-bearing parts, and they are already computed.
        """
        try:
            if not self.qa.available():
                return
            yield from self.qa.stream(rec.query, rec, rec.evidence)
        except Exception as exc:  # noqa: BLE001 - deliberately broad
            print(f"[qa] explanation skipped: {type(exc).__name__}: {exc}")

    def stream(self, query: str, top_k_drugs: int = 5):
        """Yield ('text', chunk) frames, then one ('data', Recommendation).

        Ordering is fixed and not the model's choice: escalation banner, then
        the recommender's assessment, then generated prose, then the numbered
        citations that the prose's [n] markers refer to.
        """
        rec = self.run(query, top_k_drugs=top_k_drugs)

        banner = rec.render_red_flag()
        if banner:
            # Emergency terms escalate whatever the classifier made of the
            # text, and before anything else is said.
            yield "text", banner + "\n"

        if rec.confidence_band == "low":
            # The measurement, not a guess: below 0.20 the classifier is right
            # about 14% of the time, which is the state where the honest move
            # is to ask rather than answer. A generated question ("you said
            # fever - how long, and how high?") is worth more than a fixed
            # sentence, and no data frame is emitted, so the UI offers no
            # report for a condition nothing identified.
            asked = False
            for piece in self._ask_for_detail(rec.query):
                asked = True
                yield "text", piece
            if not asked:
                yield "text", rec.render_assessment()
            # No data frame on purpose: there is no assessment to report, so
            # the UI must not offer a report document for one.
            return

        yield "text", rec.render_assessment() + "\n\n"

        pieces: list[str] = []
        for piece in self._explain(rec):
            pieces.append(piece)
            yield "text", piece
        rec.explanation = "".join(pieces)

        if not rec.explanation:
            # Say why, rather than letting the answer look truncated.
            status = self.qa_status()
            if not status.get("ready"):
                yield "text", f"\n(QA model unavailable: {status.get('detail')})\n"

        yield "text", rec.render_citations()
        yield "data", rec


def _load_config() -> dict:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "I have been feeling anxious and cannot sleep"
    print(PrescriptionPipeline().run(q).render())
