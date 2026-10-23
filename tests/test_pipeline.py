"""Tests for the parts that must not silently regress.

    pytest tests/ -v

Tests needing the trained recommender skip cleanly when it is absent, so this
suite is useful from the first commit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def cfg() -> dict:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="session")
def retriever(cfg):
    from src.rag.retriever import EvidenceRetriever

    if not (ROOT / cfg["paths"]["chroma"]).exists():
        pytest.skip("evidence index not set up")
    return EvidenceRetriever(cfg)


class TestDatasetIntegrity:
    """The 50k dataset failed exactly these checks. Guard the replacements."""

    def test_processed_splits_do_not_share_text(self, cfg):
        import pandas as pd

        proc = ROOT / cfg["paths"]["processed"]
        if not (proc / "recommender_train.csv").exists():
            pytest.skip("run scripts/02_prepare_data.py --recommender")

        train = pd.read_csv(proc / "recommender_train.csv")
        test = pd.read_csv(proc / "recommender_test.csv")
        overlap = set(train["review"]) & set(test["review"])
        assert not overlap, f"{len(overlap)} reviews appear in both train and test"

    def test_training_data_has_real_variation(self, cfg):
        """Guards against a templated dataset sneaking back in."""
        import pandas as pd

        proc = ROOT / cfg["paths"]["processed"]
        if not (proc / "recommender_train.csv").exists():
            pytest.skip("run scripts/02_prepare_data.py --recommender")

        train = pd.read_csv(proc / "recommender_train.csv")
        distinct_ratio = train["review"].nunique() / len(train)
        assert distinct_ratio > 0.9, (
            f"only {distinct_ratio:.1%} of reviews are distinct - this looks "
            f"templated, like the 50k dataset that was rejected"
        )
        assert train["condition"].nunique() >= 20


class TestRetriever:
    def test_returns_evidence_with_provenance(self, retriever):
        result = retriever.retrieve("what causes keratoderma with woolly hair")
        assert result.is_grounded
        top = result.evidence[0]
        assert top.text
        assert top.source_url.startswith("http")
        assert 0.0 <= top.relevance <= 1.0

    def test_citation_is_numbered_and_linked(self, retriever):
        result = retriever.retrieve("asthma treatment")
        if not result.is_grounded:
            pytest.skip("no evidence for probe query")
        citation = result.evidence[0].citation(1)
        assert citation.startswith("[1]")

    def test_distance_threshold_filters(self, retriever):
        """A near-zero threshold must reject everything, not fail open."""
        result = retriever.retrieve("asthma treatment", max_distance=0.001)
        assert not result.evidence
        assert result.filtered_all

    def test_nonsense_query_is_not_force_matched(self, retriever):
        """Off-topic text should not be handed a confident citation."""
        result = retriever.retrieve(
            "quarterly consolidated revenue guidance for semiconductor fabrication"
        )
        if result.evidence:
            assert result.evidence[0].relevance < 0.75


class TestSafety:
    def test_red_flag_terms_detected(self, cfg):
        from src.rag.pipeline import PrescriptionPipeline

        pipe = PrescriptionPipeline(cfg, load_recommender=False)
        flags = pipe.check_red_flags("I have chest pain and shortness of breath")
        assert "chest pain" in flags
        assert "shortness of breath" in flags

    def test_benign_text_has_no_red_flags(self, cfg):
        from src.rag.pipeline import PrescriptionPipeline

        pipe = PrescriptionPipeline(cfg, load_recommender=False)
        assert pipe.check_red_flags("mild itchy skin rash on my arm") == []

    def test_disclaimer_is_configured(self, cfg):
        text = cfg["safety"]["disclaimer"].lower()
        assert "not a prescription" in text
        assert "clinician" in text


class TestRecommendation:
    def test_ungrounded_recommendation_says_so(self, cfg):
        """An empty evidence list must render as UNVERIFIED, never as silence."""
        from src.rag.pipeline import Recommendation

        rec = Recommendation(
            query="test", condition="Asthma", condition_confidence=0.9,
            drugs=[("Salbutamol", 0.8)], evidence=[], grounded=False,
            disclaimer=cfg["safety"]["disclaimer"],
        )
        # Case-insensitive: the renderer emits Markdown for the chat, so the
        # exact casing and emphasis are presentation. What must not change is
        # that both words are said at all.
        rendered = rec.render().lower()
        assert "unverified" in rendered
        assert "none found" in rendered

    def test_red_flag_dominates_the_output(self, cfg):
        from src.rag.pipeline import Recommendation

        rec = Recommendation(
            query="chest pain", condition="Heart Disease", condition_confidence=0.7,
            drugs=[("Aspirin", 0.6)], red_flag=True, red_flag_terms=["chest pain"],
            disclaimer=cfg["safety"]["disclaimer"],
        )
        rendered = rec.render()
        assert "URGENT" in rendered
        # The warning must come before the medication list.
        assert rendered.index("URGENT") < rendered.index("Aspirin")


class TestRecommenderModel:
    def test_predicts_when_trained(self, cfg):
        from src.models.recommender import RecommenderPipeline

        model_dir = ROOT / cfg["recommender"]["output_dir"]
        if not (model_dir / "pytorch_model.bin").exists():
            pytest.skip("recommender not trained")

        out = RecommenderPipeline(model_dir).predict(
            "I have been feeling very anxious and cannot sleep at night"
        )
        assert out.condition
        assert 0.0 <= out.condition_confidence <= 1.0
        assert len(out.drugs) > 0
        scores = [s for _, s in out.drugs]
        assert scores == sorted(scores, reverse=True), "drugs must be rank-ordered"


class TestQAExplainer:
    """The QA model is optional. These guard the two ways that can go wrong:
    a machine without the 16 GB base must degrade, and the model must never be
    able to suppress the safety blocks."""

    def test_status_is_honest_about_what_is_missing(self, cfg):
        from src.models.qa import MedicalQA

        status = MedicalQA(cfg).status()
        assert status.ready == (status.adapter and status.base_cached)
        # An unusable model must say which piece is absent, not just "false".
        if not status.ready:
            assert status.detail.strip()

    def test_prompt_carries_only_the_given_evidence(self, cfg):
        """The excerpts are the model's whole world - it must be told so."""
        from src.models.qa import SYSTEM_PROMPT

        assert "ONLY the evidence excerpts" in SYSTEM_PROMPT
        # No dose, route or frequency: the drug list is an association, and a
        # generated dosage would read as a prescription.
        assert "dose" in SYSTEM_PROMPT

    def test_generated_prose_cannot_displace_the_red_flag(self, cfg):
        """Explanation text is inserted after the banner, never before it."""
        from src.rag.pipeline import Recommendation

        rec = Recommendation(
            query="chest pain", condition="Heart Disease", condition_confidence=0.7,
            drugs=[("Aspirin", 0.6)], red_flag=True, red_flag_terms=["chest pain"],
            disclaimer=cfg["safety"]["disclaimer"],
            explanation="Reassuring prose that should not come first.",
        )
        rendered = rec.render()
        assert rendered.index("URGENT") < rendered.index("Reassuring prose")
        # And the disclaimer still closes the answer.
        assert rendered.index("Reassuring prose") < rendered.index("Research and")

    def test_explanation_is_absent_not_fatal_when_model_is_missing(self, cfg):
        """A pipeline whose QA model cannot load still produces a full answer."""
        from src.rag.pipeline import PrescriptionPipeline

        model_dir = ROOT / cfg["recommender"]["output_dir"]
        if not (model_dir / "pytorch_model.bin").exists():
            pytest.skip("recommender not trained")
        if not (ROOT / cfg["paths"]["chroma"]).exists():
            pytest.skip("evidence index not set up")

        pipeline = PrescriptionPipeline(cfg)
        # Point the explainer at a directory that holds no adapter.
        pipeline._qa = _UnavailableQA()

        frames = list(pipeline.stream("a dry cough that has lasted three weeks"))
        kinds = [k for k, _ in frames]
        assert kinds[-1] == "data", "the structured payload must always land"

        text = "".join(v for k, v in frames if k == "text")
        assert "Likely condition" in text
        assert "QA model unavailable" in text
        assert cfg["safety"]["disclaimer"].split()[0] in text


class _UnavailableQA:
    """Stands in for a MedicalQA on a machine that never downloaded the base."""

    def available(self) -> bool:
        return False

    def status(self):
        from src.models.qa import QAStatus

        return QAStatus(ready=False, adapter=True, base_cached=False,
                        detail="base model is not in the local HF cache")


class TestConversationalGate:
    """A greeting must never come back as a diagnosis.

    The recommender has no "none of the above" class, so it labels any input.
    Asked to classify "hello" it answered "Pain" at 5.8% - which the UI then
    rendered as an assessment.
    """

    @pytest.mark.parametrize("text", [
        "hello", "hi", "hey", "good morning", "thanks", "thank you", "ok",
        "yes", "no", "bye", "test", "what can you do", "who are you",
        "how does this work", "are you a doctor", "tell me a joke", "",
    ])
    def test_chatter_is_not_a_symptom(self, text):
        from src.rag.pipeline import classify_input

        assert classify_input(text) != "symptom", f"{text!r} would be diagnosed"

    @pytest.mark.parametrize("text", [
        "persistent dry cough for three weeks, worse at night",
        "hello, I have had a persistent cough for two weeks",
        "hi, burning pain in both feet at night",
        "thanks to the last medication my rash is worse",
        "no appetite and losing weight for a month",
        "ok so I have had heartburn every evening since May",
        "test result showed high blood sugar and I am always thirsty",
    ])
    def test_real_descriptions_are_never_gated(self, text):
        """The dangerous direction: a greeting *prefix* must not gate a symptom."""
        from src.rag.pipeline import classify_input

        assert classify_input(text) == "symptom", f"{text!r} was wrongly gated"


class TestConfidenceHonesty:
    """Thresholds come from measured accuracy per confidence bucket, not taste.

    On the 7,128-row test split: <0.20 is ~14% accurate, 0.20-0.45 is 19-29%,
    0.60+ is 84%.
    """

    def test_low_confidence_does_not_lead_with_a_condition(self, cfg):
        from src.rag.pipeline import Recommendation

        rec = Recommendation(
            query="hello", condition="Pain", condition_confidence=0.058,
            drugs=[("Nortriptyline", 0.31)], disclaimer=cfg["safety"]["disclaimer"],
        )
        assert rec.confidence_band == "low"
        rendered = rec.render_assessment()
        # The honest statement must come before the condition name.
        assert rendered.index("could not identify") < rendered.index("Pain")
        assert "Likely condition" not in rendered

    def test_moderate_confidence_is_labelled_a_hypothesis(self, cfg):
        from src.rag.pipeline import Recommendation

        rec = Recommendation(
            query="x", condition="Pain", condition_confidence=0.30,
            drugs=[("Nortriptyline", 0.31)], disclaimer=cfg["safety"]["disclaimer"],
        )
        assert rec.confidence_band == "moderate"
        assert "hypothesis" in rec.render_assessment()

    def test_high_confidence_reads_normally(self, cfg):
        from src.rag.pipeline import Recommendation

        rec = Recommendation(
            query="x", condition="Cough", condition_confidence=0.72,
            drugs=[("Benzonatate", 0.31)], disclaimer=cfg["safety"]["disclaimer"],
        )
        assert rec.confidence_band == "high"
        rendered = rec.render_assessment()
        # Leads with the condition (Markdown emphasis aside) and adds no caveat.
        assert rendered.lower().lstrip("*").startswith("likely condition")
        assert "hypothesis" not in rendered

    def test_band_boundaries_match_the_measured_buckets(self, cfg):
        from src.rag.pipeline import Recommendation

        def band(c):
            return Recommendation(query="x", condition="C",
                                  condition_confidence=c, drugs=[]).confidence_band

        assert band(0.199) == "low" and band(0.20) == "moderate"
        assert band(0.449) == "moderate" and band(0.45) == "high"
