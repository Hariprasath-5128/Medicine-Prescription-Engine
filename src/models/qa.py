"""QDoRA medical-QA model: the fine-tuned adapter from `04_train_qa_dora.py`.

    from src.models.qa import MedicalQA
    qa = MedicalQA(cfg)
    for piece in qa.stream(query, recommendation, evidence):
        ...

The adapter is trained on UltraMedical prose, so it explains; it does not
decide. Three things are therefore kept *out* of its hands and rendered
deterministically by the pipeline:

  * the red-flag escalation - a generated paragraph must never be able to
    soften "go to an emergency department now";
  * the safety disclaimer;
  * the drug list itself, which comes from the recommender.

The model's job is to turn the recommender's output and the retrieved chunks
into readable prose that cites those chunks. It is given nothing else, and is
told to say so when the evidence does not cover something - the same honesty
rule the retriever already follows.

Loading is deliberately lazy and failure is deliberately soft: the 8B base is
16 GB, and a machine that has not downloaded it must still serve the
recommender + RAG path. `status()` reports why it cannot run, and callers fall
back to the template renderer rather than erroring.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# The Xet CDN backend exits silently on Windows mid-download (see README), and
# a half-materialised shard looks exactly like a missing one. Set before any
# huggingface_hub call that might fetch.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = Path(__file__).resolve().parents[2]

SYSTEM_PROMPT = """You are a clinical decision-support assistant. You explain a \
recommendation that has already been produced by other components; you do not \
produce it yourself.

Rules, in order of importance:
1. Use ONLY the evidence excerpts provided. If they do not cover a point, say \
so plainly - never fill the gap from memory.
2. Cite excerpts inline by number, like [1] or [2], wherever you rely on one.
3. The medication list is a statistical association from patient reviews, not a \
prescription. Never give a dose, route, frequency or duration.
4. Be concise: three to five short paragraphs. Write for a clinician who will \
verify you."""

# Files the base model actually needs. Downloading the whole repo would also
# pull `original/consolidated.00.pth`, a second full copy of the weights.
BASE_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"]

# Chat-template role words. With skip_special_tokens=True the surrounding
# `<|start_header_id|>` markers vanish but the bare word does not, so a leaked
# header arrives as a plain "assistant" glued to the last sentence.
_ROLE_WORDS = ("assistant", "user", "system")
# Long enough to hold the longest role word plus adjacent whitespace.
_TAIL_GUARD = 16


def _strip_trailing_role(text: str) -> str:
    """Drop a chat role word left dangling at the very end of a generation."""
    out = text.rstrip()
    for word in _ROLE_WORDS:
        if out.lower().endswith(word):
            return out[: -len(word)].rstrip()
    return text


@dataclass
class QAStatus:
    """Why the QA model is or is not usable, in a form /health can show."""

    ready: bool
    adapter: bool
    base_cached: bool
    detail: str

    def to_dict(self) -> dict:
        return {"ready": self.ready, "adapter_present": self.adapter,
                "base_model_cached": self.base_cached, "detail": self.detail}


def resolve_base_dir(repo_id: str) -> Path | None:
    """Local snapshot path for `repo_id`, or None if it is not fully cached.

    `local_files_only=True` is what makes this a *check* rather than a 16 GB
    download: it raises instead of fetching when a shard is missing.
    """
    if Path(repo_id).is_dir():
        return Path(repo_id)

    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id, allow_patterns=BASE_PATTERNS,
                                      local_files_only=True))
    except Exception:
        return None


class MedicalQA:
    """Lazily-loaded 4-bit base + DoRA adapter, with a streaming interface."""

    def __init__(self, config: dict, adapter_dir: str | Path | None = None,
                 small: bool = False):
        self.cfg = config
        qc = config["qa_model"]
        self.base_id: str = qc["base_small"] if small else qc.get("base", qc.get("base_model"))
        self.adapter_dir = Path(adapter_dir or ROOT / qc["train"]["output_dir"])
        # Adapter folded into the weights by scripts/08_merge_qa_adapter.py.
        # Preferred whenever present: an unmerged DoRA adapter re-derives its
        # magnitude term every forward pass and generates 6.4x slower.
        self.merged_dir = ROOT / qc.get("merged_dir", "artifacts/qa-merged")
        gen = qc.get("generate", {}) or {}
        self.max_new_tokens = int(gen.get("max_new_tokens", 512))
        self.temperature = float(gen.get("temperature", 0.3))
        self.top_p = float(gen.get("top_p", 0.9))
        self.max_evidence_chars = int(gen.get("max_evidence_chars", 900))
        self._model = None
        self._tokenizer = None
        self._stop_ids: list[int] = []

    # -- availability ------------------------------------------------------

    @property
    def merged(self) -> bool:
        """True when a pre-merged model is on disk, which is the fast path."""
        return (self.merged_dir / "config.json").exists()

    def status(self) -> QAStatus:
        adapter = (self.adapter_dir / "adapter_config.json").exists()
        base = resolve_base_dir(self.base_id) is not None

        if self.merged:
            # Self-contained: it needs neither the HF cache nor the adapter.
            return QAStatus(ready=True, adapter=adapter, base_cached=base,
                            detail=f"merged model at {self.merged_dir} "
                                   f"(adapter already folded in)")
        if not adapter:
            detail = (f"no adapter at {self.adapter_dir} - run "
                      f"scripts/04_train_qa_dora.py, or copy it from the "
                      f"machine that trained it")
        elif not base:
            detail = (f"base model {self.base_id} is not in the local HF cache "
                      f"(~16 GB). Run: python scripts/06_fetch_qa_base.py")
        else:
            detail = (f"{self.base_id} + UNMERGED DoRA adapter - generation is "
                      f"~6x slower than it needs to be. Run: "
                      f"python scripts/08_merge_qa_adapter.py")
        return QAStatus(ready=adapter and base, adapter=adapter,
                        base_cached=base, detail=detail)

    def available(self) -> bool:
        return self.status().ready

    # -- loading -----------------------------------------------------------

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from peft import PeftModel  # noqa: F401 - adapter path only
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  BitsAndBytesConfig)

        st = self.status()
        if not st.ready:
            raise RuntimeError(st.detail)

        qc = self.cfg["qa_model"]
        # A merged model carries its own weights and tokenizer; the adapter
        # path still needs the base from the HF cache.
        weights_dir = self.merged_dir if self.merged else resolve_base_dir(self.base_id)

        # Tokenizer from the adapter dir: the fine-tune saved its own copy, and
        # the chat template there is the one the adapter was actually trained
        # against. Taking it from the base would silently change the format.
        # 08_merge_qa_adapter.py copies that same tokenizer into the merged dir.
        tok = AutoTokenizer.from_pretrained(
            self.merged_dir if self.merged else self.adapter_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        quant = None
        if (qc.get("load_in_4bit", False) or qc.get("load_in_8bit", False)) and torch.cuda.is_available():
            quant = BitsAndBytesConfig(
                load_in_4bit=qc.get("load_in_4bit", False),
                load_in_8bit=qc.get("load_in_8bit", False),
                bnb_4bit_quant_type=qc.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_compute_dtype=getattr(torch, qc.get("bnb_4bit_compute_dtype", "bfloat16")),
                bnb_4bit_use_double_quant=qc.get("bnb_4bit_use_double_quant", True),
            )

        kwargs: dict = {}
        if quant is not None:
            kwargs["quantization_config"] = quant
            kwargs["device_map"] = {"": 0}
        elif torch.cuda.is_available():
            kwargs["dtype"] = torch.bfloat16
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["dtype"] = torch.float32

        model = AutoModelForCausalLM.from_pretrained(weights_dir, **kwargs)
        if not self.merged:
            model = PeftModel.from_pretrained(model, self.adapter_dir)
        model.eval()
        # Training disabled the KV cache for gradient checkpointing. Generating
        # without it is roughly an order of magnitude slower.
        model.config.use_cache = True

        # This base ships the *base* Llama-3 eos (`<|end_of_text|>`), not the
        # instruct one. The chat template ends every turn with `<|eot_id|>`, so
        # with eos alone generation does not stop at the end of the answer: it
        # runs to max_new_tokens, opens a fresh `<|start_header_id|>assistant`
        # turn, and that header's bare word survives skip_special_tokens and
        # lands in the visible answer as a trailing "assistant".
        stop = {tok.eos_token_id}
        for name in ("<|eot_id|>", "<|end_of_text|>"):
            tid = tok.convert_tokens_to_ids(name)
            # convert_tokens_to_ids returns unk_token_id for an absent token.
            if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
                stop.add(tid)
        self._stop_ids = sorted(i for i in stop if i is not None)

        self._tokenizer, self._model = tok, model

    # -- prompting ---------------------------------------------------------

    def build_prompt(self, query: str, recommendation=None, evidence=None) -> str:
        """Render the grounded user turn using the adapter's own chat template."""
        lines = [f"Patient description: {query}", ""]

        if recommendation is not None:
            lines.append(
                f"The classifier's assessment: {recommendation.condition} "
                f"({recommendation.condition_confidence:.0%} confidence)."
            )
            if recommendation.alternatives:
                alts = ", ".join(f"{n} ({s:.0%})"
                                 for n, s in recommendation.alternatives)
                lines.append(f"Other conditions it considered: {alts}.")
            if recommendation.drugs:
                drugs = ", ".join(n for n, _ in recommendation.drugs)
                lines.append(
                    f"Medications associated with that condition in patient-"
                    f"reported data: {drugs}."
                )
            lines.append("")

        if evidence:
            lines.append("Evidence excerpts:")
            for i, ev in enumerate(evidence, 1):
                if isinstance(ev, dict):
                    get = ev.get
                else:
                    def get(key, default="", _e=ev):
                        return getattr(_e, key, default)
                title = get("question_focus") or get("document_id") or "source"
                section = get("section") or ""
                text = " ".join(str(get("text", "")).split())[:self.max_evidence_chars]
                head = f"[{i}] {str(title).title()}"
                if section:
                    head += f" - {section}"
                lines.append(f"{head}: {text}")
        else:
            lines.append(
                "Evidence excerpts: NONE. No chunk in the corpus passed the "
                "relevance threshold, so state clearly that this assessment is "
                "unverified and explain what would be needed to confirm it."
            )

        lines += ["", "Explain the assessment to the reviewing clinician, "
                      "citing the excerpts by number."]

        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "\n".join(lines)}]
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # -- generation --------------------------------------------------------

    def stream(self, query: str, recommendation=None,
               evidence=None) -> Iterator[str]:
        """Yield text as it is generated. Raises if the model is unavailable."""
        self.load()
        yield from self._stream_prompt(
            self.build_prompt(query, recommendation, evidence or []),
            max_new_tokens=self.max_new_tokens,
        )

    def _stream_prompt(self, prompt: str, max_new_tokens: int) -> Iterator[str]:
        """Stream one already-rendered prompt. Shared by every generating call."""
        import torch
        from transformers import TextIteratorStreamer

        self.load()
        inputs = self._tokenizer(prompt, return_tensors="pt",
                                 add_special_tokens=False).to(self._model.device)

        streamer = TextIteratorStreamer(self._tokenizer, skip_prompt=True,
                                        skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=self.temperature > 0,
            top_p=self.top_p,
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._stop_ids or self._tokenizer.eos_token_id,
        )
        if self.temperature > 0:
            kwargs["temperature"] = self.temperature

        error: list[BaseException] = []

        def run():
            try:
                with torch.no_grad():
                    self._model.generate(**kwargs)
            except BaseException as exc:  # re-raised once the stream drains
                error.append(exc)
                # Without this the consumer blocks forever when generate dies.
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        # Belt and braces over the eos fix in load(). `04_train_qa_dora.to_text`
        # builds targets with apply_chat_template(), whose template appends a
        # trailing assistant header unconditionally - so the adapter was trained
        # to emit one and actively wants to. Hold back a short tail so a role
        # word at the very end can be removed before anyone sees it, without
        # delaying the rest of the stream.
        tail = ""
        for piece in streamer:
            tail += piece
            if len(tail) > _TAIL_GUARD:
                yield tail[:-_TAIL_GUARD]
                tail = tail[-_TAIL_GUARD:]
        cleaned = _strip_trailing_role(tail)
        if cleaned:
            yield cleaned

        thread.join()
        if error:
            raise error[0]

    def generate(self, query: str, recommendation=None, evidence=None) -> str:
        return "".join(self.stream(query, recommendation, evidence))

    # -- intent ------------------------------------------------------------

    def _classify(self, system: str, user: str, labels: tuple[str, ...],
                  max_new_tokens: int = 8) -> str | None:
        """Greedy one-word classification. None when no label is recognised.

        The model often echoes the input before answering ("hello\\n\\nVAGUE"),
        so this searches the whole output rather than only its first token, and
        reads the last line first - the answer, when a preamble is emitted, is
        at the end.
        """
        import torch

        self.load()
        prompt = self._tokenizer.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt",
                                 add_special_tokens=False).to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._stop_ids or self._tokenizer.eos_token_id,
            )
        answer = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip().upper()

        for line in reversed([ln.strip() for ln in answer.splitlines() if ln.strip()]):
            for label in labels:
                if line.startswith(label):
                    return label
        for label in labels:      # last resort: anywhere in the output
            if label in answer:
                return label
        return None

    def is_health_related(self, text: str) -> bool | None:
        """Is this message about health at all? None when the model won't say.

        Deliberately the *only* thing the model is asked to judge here. An
        earlier version also asked it to rate how detailed the message was, and
        it was hopeless at that - it called "persistent dry cough for three
        weeks, worse at night" THIN. "Is this about health" it does well: 21/22
        on a mixed set.

        Whether there is *enough* detail is not guesswork either, because the
        recommender's confidence is calibrated (see Recommendation.
        confidence_band): below 0.20 it is right about 14% of the time, which
        is precisely the state where more detail is needed. So that question is
        answered with a measurement instead of a second opinion.

        The examples are carried in the prompt because bare instructions had
        the model calling a one-word "cough" unrelated - the direction that
        costs a real patient description.
        """
        answer = self._classify(
            system="You label messages sent to a medical triage tool. Answer "
                   "with one word: YES or NO.",
            user="Does this message mention a health symptom, illness, injury, "
                 "or medication?\n\n"
                 "Examples:\n"
                 "'cough' -> YES\n"
                 "'feverr and coughin' -> YES\n"
                 "'my head hurts' -> YES\n"
                 "'i take metformin' -> YES\n"
                 "'hello' -> NO\n"
                 "'okok' -> NO\n"
                 "'how do I cook rice' -> NO\n"
                 "'what is the spelling of boy' -> NO\n\n"
                 f"Message: {text!r} ->",
            labels=("YES", "NO"),
        )
        if answer == "YES":
            return True
        if answer == "NO":
            return False
        return None

    def stream_detail_request(self, text: str) -> Iterator[str]:
        """Ask for the specific detail this message is missing.

        Generated rather than canned: "you said fever - how long, and how high?"
        is a different question from "you said rash - where, and does it itch?",
        and a single fixed sentence covering both teaches the reader nothing.
        """
        self.load()
        prompt = self._tokenizer.apply_chat_template(
            [{"role": "system", "content":
              "You are the intake step of a medical triage tool. The person "
              "has described something too briefly to assess. Ask for what is "
              "missing.\n\n"
              "Rules:\n"
              "1. Acknowledge specifically what they did say.\n"
              "2. Ask for two or three concrete details that would help - "
              "chosen for THIS complaint, not a generic list.\n"
              "3. Do not diagnose, do not name conditions, do not suggest "
              "medications.\n"
              "4. Three sentences at most. Plain, warm, direct."},
             {"role": "user", "content":
              f"They wrote: {text!r}\n\nAsk them for the missing detail."}],
            tokenize=False, add_generation_prompt=True,
        )
        yield from self._stream_prompt(prompt, max_new_tokens=160)

    def is_symptom_description(self, text: str) -> bool | None:
        """Does this message describe symptoms? None when the model cannot say.

        A word list cannot do this job. It catches "hello" and misses "okok",
        "what is the spelling of boy", and every other thing a person might
        type - each of which the recommender will otherwise label as a
        condition, because it has no "none of the above" class.

        So ask the medical model that is already loaded. Two tokens of greedy
        decoding, ~0.3 s, and it generalises to input nobody enumerated.
        Returns None rather than guessing if the answer is not a clear yes/no,
        and the caller then falls back to letting the text through - a missed
        gate shows an over-confident assessment, but a false gate refuses to
        look at a real patient description, which is worse.
        """
        import torch

        self.load()
        prompt = self._tokenizer.apply_chat_template(
            [{"role": "system", "content":
              "You label messages sent to a medical triage tool. Answer with "
              "one word: YES or NO."},
             {"role": "user", "content":
              f"Does this message describe a physical or mental health "
              f"symptom, complaint, or medical history?\n\n"
              f"Message: {text!r}\n\n"
              f"Answer YES if it mentions any symptom, illness, injury or "
              f"medication, even briefly or with poor spelling. Answer NO for "
              f"greetings, small talk, thanks, questions about this tool, and "
              f"anything unrelated to health."}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt",
                                 add_special_tokens=False).to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs, max_new_tokens=3, do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._stop_ids or self._tokenizer.eos_token_id,
            )
        answer = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip().upper()

        if answer.startswith("YES"):
            return True
        if answer.startswith("NO"):
            return False
        return None


if __name__ == "__main__":  # smoke test: python -m src.models.qa "<symptoms>"
    import sys

    import yaml

    sys.path.insert(0, str(ROOT))
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        _cfg = yaml.safe_load(fh)

    _qa = MedicalQA(_cfg)
    _st = _qa.status()
    print(f"ready={_st.ready}  {_st.detail}")
    if not _st.ready:
        raise SystemExit(1)

    _q = " ".join(sys.argv[1:]) or "persistent cough with mucus for two weeks"
    from src.rag.retriever import EvidenceRetriever

    _result = EvidenceRetriever(_cfg).retrieve(f"{_q} treatment and management")
    for _piece in _qa.stream(_q, None, _result.evidence):
        print(_piece, end="", flush=True)
    print()
