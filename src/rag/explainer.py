"""Evidence-conditioned QDoRA explanation generation.

The recommender remains responsible for condition and medication scores.
This module only verbalizes the already-computed result and accepted evidence.
It refuses to generate a grounded explanation when retrieval returns no evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ExplanationResult:
    text: str
    citations: list[int]
    model_name: str


class QDoRAExplainer:
    """Lazy inference wrapper for a locally trained PEFT DoRA adapter."""

    def __init__(self, config: dict):
        self.cfg = config
        self.qa_cfg = config["qa_model"]
        self.inference_cfg = self.qa_cfg.get("inference", {})
        self.adapter_dir = ROOT / self.qa_cfg["train"]["output_dir"]
        self._model = None
        self._tokenizer = None
        self._model_name: str | None = None

    @property
    def is_available(self) -> bool:
        # Training artifacts are intentionally not committed to the repository.
        return (self.adapter_dir / "adapter_config.json").is_file()

    @staticmethod
    def build_messages(
        query: str,
        condition: str,
        condition_confidence: float,
        alternatives: Sequence[tuple[str, float]],
        drugs: Sequence[tuple[str, float]],
        evidence: Sequence,
    ) -> list[dict[str, str]]:
        if not evidence:
            raise ValueError("A grounded explanation requires at least one accepted evidence passage.")

        alternative_text = (
            "; ".join(f"{name} ({score:.3f})" for name, score in alternatives)
            or "None returned"
        )
        drug_text = (
            "; ".join(f"{name} (association score {score:.3f})" for name, score in drugs)
            or "None returned"
        )

        passages = []
        for index, item in enumerate(evidence, 1):
            source = getattr(item, "source_url", "") or "not recorded"
            document_id = getattr(item, "document_id", "") or "not recorded"
            section = getattr(item, "section", "") or "not recorded"
            passage = " ".join(str(getattr(item, "text", "")).split())
            # Keep the prompt bounded; the source text remains available in the
            # structured evidence response for inspection.
            passage = passage[:900]
            passages.append(
                f"[{index}] document_id={document_id}; section={section}; "
                f"source_url={source}\n{passage}"
            )

        system = (
            "You are the explanation component of a research clinical decision-support "
            "pipeline. You do not diagnose, prescribe, or determine medication suitability. "
            "Condition prediction and medication ranking have already been produced by a "
            "separate discriminative model. Treat medication scores only as associations "
            "learned from patient-reported drug reviews, not as treatment recommendations. "
            "The retrieved corpus is general disease/health information and does not establish "
            "drug efficacy, contraindication safety, interactions, dose, or patient-specific "
            "suitability. Explain the predicted condition cautiously and use only the supplied "
            "passages for evidence-backed factual claims. Cite a supplied passage using its "
            "exact bracket number, such as [1]. Never invent citations, sources, clinical facts, "
            "or missing patient details. If the passages do not support a claim, say that the "
            "available evidence does not establish it. Do not provide medication dosing or "
            "tell the reader to start, stop, or change medication. State that clinician review "
            "is required."
        )
        user = (
            f"Symptom narrative:\n{query}\n\n"
            f"Discriminative model output:\n"
            f"Predicted condition: {condition}\n"
            f"Softmax confidence: {condition_confidence:.4f}\n"
            f"Alternative conditions: {alternative_text}\n"
            f"Ranked medication associations: {drug_text}\n\n"
            "Accepted retrieved evidence (cite only these numbered passages):\n"
            + "\n\n".join(passages)
            + "\n\nWrite a concise explanation that distinguishes the model prediction "
            "from established clinical evidence. Explain what the passages support, note "
            "what they do not establish about the ranked medication associations, and avoid "
            "presenting the output as a prescription."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _keep_valid_citations(text: str, evidence_count: int) -> tuple[str, list[int]]:
        seen: list[int] = []

        def replace(match: re.Match[str]) -> str:
            number = int(match.group(1))
            if 1 <= number <= evidence_count:
                if number not in seen:
                    seen.append(number)
                return match.group(0)
            return ""

        cleaned = re.sub(r"\[(\d+)\]", replace, text)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        return cleaned.strip(), seen

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.is_available:
            raise FileNotFoundError(
                f"QDoRA adapter not found at {self.adapter_dir}. "
                "Run scripts/04_train_qa_dora.py first."
            )

        import torch
        from peft import PeftConfig, PeftModel
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        peft_cfg = PeftConfig.from_pretrained(self.adapter_dir)
        base_name = (
            getattr(peft_cfg, "base_model_name_or_path", None)
            or self.qa_cfg["base"]
        )
        compute_dtype = getattr(
            torch, self.qa_cfg.get("bnb_4bit_compute_dtype", "bfloat16")
        )
        quantization = BitsAndBytesConfig(
            load_in_4bit=self.qa_cfg.get("load_in_4bit", True),
            bnb_4bit_quant_type=self.qa_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=self.qa_cfg.get(
                "bnb_4bit_use_double_quant", True
            ),
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_name,
            quantization_config=quantization,
            device_map=self.inference_cfg.get("device_map", "auto"),
            trust_remote_code=True,
        )
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.adapter_dir, trust_remote_code=True
            )
        except (OSError, ValueError):
            tokenizer = AutoTokenizer.from_pretrained(
                base_name, trust_remote_code=True
            )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        self._model = PeftModel.from_pretrained(
            base_model, self.adapter_dir, is_trainable=False
        )
        self._model.eval()
        self._tokenizer = tokenizer
        self._model_name = base_name

    @torch.inference_mode() if False else (lambda fn: fn)
    def generate(
        self,
        query: str,
        condition: str,
        condition_confidence: float,
        alternatives: Sequence[tuple[str, float]],
        drugs: Sequence[tuple[str, float]],
        evidence: Sequence,
    ) -> ExplanationResult:
        """Generate an evidence-conditioned explanation from accepted passages."""
        if not evidence:
            raise ValueError("Refusing to generate a grounded explanation without evidence.")
        self._load()

        import torch

        messages = self.build_messages(
            query, condition, condition_confidence, alternatives, drugs, evidence
        )
        if getattr(self._tokenizer, "chat_template", None):
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = "\n\n".join(
                f"{message['role'].upper()}: {message['content']}"
                for message in messages
            ) + "\n\nASSISTANT:"

        max_input_tokens = int(self.inference_cfg.get("max_input_tokens", 2048))
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        input_device = self._model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}

        output = self._model.generate(
            **inputs,
            max_new_tokens=int(self.inference_cfg.get("max_new_tokens", 384)),
            do_sample=bool(self.inference_cfg.get("do_sample", False)),
            repetition_penalty=float(
                self.inference_cfg.get("repetition_penalty", 1.05)
            ),
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        prompt_length = inputs["input_ids"].shape[1]
        generated = self._tokenizer.decode(
            output[0][prompt_length:], skip_special_tokens=True
        ).strip()
        if not generated:
            raise RuntimeError("The QDoRA model returned an empty explanation.")

        generated, citations = self._keep_valid_citations(
            generated, len(evidence)
        )
        return ExplanationResult(
            text=generated,
            citations=citations,
            model_name=self._model_name or self.qa_cfg["base"],
        )
