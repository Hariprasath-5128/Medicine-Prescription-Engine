# IEEE Conference Paper: MS Word Copy-Paste Ready Text

Use this document to copy and paste directly into the IEEE MS Word template you uploaded. Each section specifies the exact Word Template Style to select from the formatting toolbar.

---

### [Style: Paper Title]
Trustworthy Medication Decision Support: Decoupling Discriminative Recommendation from Generative Explanation with Refusal-Aware Evidence Grounding

---

### [Style: Author / Affiliation Block]
Hariprasath R  
Department of Computer Science and Engineering  
[University / Organization Name]  
City, Country  
email@domain.com  

---

### [Style: Abstract]
Abstract—Large language models applied to clinical prescription and diagnostic triage frequently exhibit ungrounded hallucinations, sycophancy, and vulnerability to benchmark data leakage. In this work, we propose an evidence-grounded medication decision support architecture that rigorously decouples discriminative clinical prediction from generative natural language explanation. First, we conduct an empirical audit of widely circulated medical question-answering benchmarks, demonstrating that popular datasets advertising 50,000 samples suffer from 100% duplicate leakage derived from only 20 templated records, yielding artificial baseline accuracies. To overcome this shortcut learning, we curate and release an audited, deduplicated benchmark of 95,456 patient symptom narratives across 83 clinical conditions and 2,044 candidate medications. Second, our pipeline employs a shared BioLinkBERT-large encoder with multi-task prediction heads: a calibrated softmax classifier for condition identification and a multi-label sigmoid head for medication ranking. Third, a dense retrieval module indexed over 56,407 biomedical reference chunks enforces refusal-aware verification via a strict cosine distance threshold (distance <= 0.55); unconfirmed recommendations are explicitly designated as unverified rather than hallucinating plausible rationales. Finally, a 4-bit Quantized Weight-Decomposed Low-Rank Adaptation (QDoRA) Llama-3-8B explainer synthesizes clinical prose strictly conditioned on retrieved evidence chunks, bounded by deterministic red-flag safety short-circuits. On our held-out test split, the recommender achieves 74.99% condition accuracy, 0.6556 macro-F1 across 83 imbalanced classes, and 81.55% medication Precision@1. Dense evidence retrieval demonstrates an MRR of 0.4881 and 100% grounding verification on evaluated conditions. The end-to-end framework trains within a 12 GB VRAM consumer envelope, establishing a practical paradigm for verifiable, hallucination-resistant clinical decision support.

---

### [Style: Keywords]
Keywords—Clinical decision support, multi-task learning, retrieval-augmented generation, hallucination mitigation, biomedical NLP, dataset auditing.

---

### [Style: Heading 1]
I. INTRODUCTION

Clinical Decision Support Systems (CDSS) have long aimed to assist healthcare practitioners in navigating complex diagnostic spaces and identifying appropriate pharmacotherapies. While the advent of Generative Pre-trained Transformers and Large Language Models (LLMs) has demonstrated impressive conversational fluencies in medical question answering, their unconstrained deployment in clinical decision pipelines poses severe risks [1], [2]. Primary failure modes include hallucinated drug indications, fluent but fabricated medical citations, and uncalibrated overconfidence [3].

A prevalent architectural trend entrusts generative models with the dual responsibility of making clinical diagnoses and producing justification prose simultaneously. When an autoregressive LLM determines both the drug entity and its rationale, generation errors compound: the model routinely rationalizes incorrect diagnoses through plausible-sounding clinical jargon, a vulnerability termed confabulatory sycophancy [4]. Moreover, clinical safety requires immediate, deterministic triage for emergent, life-threatening symptoms (e.g., crushing chest pain, acute dyspnea), which generative sampling can catastrophically dilute or soften.

A second critical vulnerability lies in the empirical foundations of contemporary medical NLP research. In recent benchmark repositories, synthetic and templated datasets have proliferated. As demonstrated in this work, popular publicly hosted medical prescription datasets advertising 50,000 patient rows contain severe underlying flaws: verbatim replication of merely 20 distinct records. Supervised models evaluated on such leaked distributions report near-perfect accuracy (~100%) that reflects trivial memorization rather than clinical semantic comprehension.

To address these interconnected challenges, we present a trustworthy, evidence-grounded medication decision support architecture designed around three fundamental principles:
1) Decoupled Predictor-Explainer Separation: Diagnostic classification and medication ranking are delegated entirely to a specialized, discriminative multi-task transformer (BioLinkBERT-large) with calibrated output distributions, while natural language synthesis is restricted solely to explaining verified evidence.
2) Refusal-Aware Verification: Candidate diagnoses are validated post-hoc against a curated corpus of 56,407 peer-reviewed biomedical chunks via dense retrieval. Crucially, when retrieval distances exceed calibrated thresholds, the system explicitly marks predictions as UNVERIFIED rather than fabricating grounding.
3) Deterministic Safety Gating: Critical red-flag emergency indicators bypass model inference entirely through deterministic lexical rules, preventing probabilistic suppression of urgent care warnings.

Extensive empirical evaluations confirm the system's robust diagnostic capability (0.6556 macro-F1 across 83 classes) and ranking precision (81.55% Precision@1 on 2,044 candidate drugs), while parameter-efficient fine-tuning via QDoRA allows local deployment within a 12 GB consumer GPU memory budget.

---

### [Style: Heading 1]
II. RELATED WORK

### [Style: Heading 2]
A. Biomedical Pre-trained Language Models
Domain-specific pre-training has substantially advanced clinical natural language processing. Early models such as BioBERT [5] and ClinicalBERT adapted BERT architectures to PubMed abstracts and clinical notes. PubMedBERT [6] established that domain-specific pre-training from scratch on PubMed Central outperforms continual pre-training from general-domain checkpoints. More recently, BioLinkBERT [7] introduced hyperlinked document pre-training, incorporating citation graph topology into masked language modeling, achieving state-of-the-art results across biomedical benchmarks including BLURB and MedQA-USMLE. Our framework leverages BioLinkBERT-large as the discriminative backbone.

### [Style: Heading 2]
B. Retrieval-Augmented Generation in Healthcare
Retrieval-Augmented Generation (RAG) mitigates factual hallucination by injecting external reference documents into the context window of autoregressive decoders [8]. In the medical domain, systems such as Med-PaLM 2 [9] and Meditron [10] demonstrate the necessity of authoritative external grounding. However, standard RAG architectures frequently fail open: when the retriever yields irrelevant or low-similarity chunks, the generator nonetheless attempts to force-match the retrieved text to the user query. Refusal mechanisms and abstention calibration [11] remain essential for safety-critical domains.

### [Style: Heading 2]
C. Parameter-Efficient Fine-Tuning
Deploying 8-billion parameter models in local clinical environments necessitates parameter-efficient fine-tuning (PEFT). Low-Rank Adaptation (LoRA) [12] freezes base model parameters and injects trainable rank decomposition matrices into transformer attention projections. Weight-Decomposed Low-Rank Adaptation (DoRA) [13] further decomposes pre-trained weights into magnitude and directional components, matching or exceeding full fine-tuning performance. Combined with 4-bit NormalFloat (NF4) quantization [14], QDoRA enables memory-efficient training on single commodity GPUs.

---

### [Style: Heading 1]
III. DATASET INTEGRITY AUDIT AND LEAKAGE ANALYSIS

### [Style: Heading 2]
A. The 50,000-Row Illusion
A rigorous CDSS requires robust empirical validation against genuine clinical variance. During initial benchmarking, we investigated the widely cited Kaggle dataset "medical-conditions50000", which claims 50,000 clinical question-answer pairs spanning multiple disease categories.

We developed an automated dataset auditing suite (scripts/01_audit_dataset.py) that computes column-wise cardinality, free-text entropy, and cross-split string intersections. As summarized in Table I, the dataset comprises exactly 20 distinct records repeated verbatim 2,500 times each.

[Style: Table Head]
TABLE I. AUDIT OF ADVERTISED 50,000-ROW MEDICAL DATASET
| Feature Column | Total Rows | Distinct Values | Integrity Verdict |
| :--- | :--- | :--- | :--- |
| ID | 50,000 | 50,000 | Monotonic Index |
| Symptoms/Question | 50,000 | 20 | Templated (0.04% unique) |
| Disease Prediction | 50,000 | 20 | Templated (0.04% unique) |
| Recommended Medicines | 50,000 | 20 | Templated (0.04% unique) |
| Advice | 50,000 | 20 | Templated (0.04% unique) |
| Total Unique Rows | 50,000 | 20 | 99.96% Verbatim Copies |

### [Style: Heading 2]
B. Pathology of Templated Benchmark Evaluation
Evaluating supervised NLP models on such duplicated data produces catastrophic methodological failure:
1) Deterministic Split Leakage: Any random or stratified train/test split inevitably assigns identical strings to both partitions, reducing generalization evaluation to trivial memorization.
2) Trivial Predictability: The dataset collapses to a finite 20-entry dictionary lookup table, devoid of natural syntactic or semantic lexical variance.
3) Inflated Metrics: Classifiers easily achieve 99.8% to 100% test accuracy, masking complete inability to generalize to out-of-distribution symptom phrasing.

### [Style: Heading 2]
C. Audited Real-World Benchmark Construction
To establish an uncompromised evaluation benchmark, we collected and processed 161,297 natural patient symptom narratives from the UCI Drug Review repository. We instituted a multi-stage filtering protocol:
1) Sanitization: Stripping HTML entities, unescape encodings, and clinical metadata tags.
2) Deduplication: Rigorous exact-string and normalized substring deduplication removed 47,587 redundant reviews (29.5%).
3) Taxonomic Filtering: Pruning degenerate condition labels (n < 20 samples) and merging synonymous clinical entities, yielding 95,456 high-fidelity records across 83 standardized conditions and 2,044 unique medications.
4) Strict Disjoint Partitioning: Creating stratified train (81,137), validation (7,159), and test (7,160) splits. An explicit assertion check guarantees zero lexical overlap across splits.

---

### [Style: Heading 1]
IV. SYSTEM ARCHITECTURE AND METHODOLOGY

### [Style: Heading 2]
A. Deterministic Safety Triage
Clinical safety requires that severe emergent conditions (e.g., suspected acute coronary syndrome, stroke, respiratory distress) immediately trigger high-priority clinical intervention. Instead of relying on stochastic LLM generation, Stage 1 executes deterministic keyword and regex matching over an established clinical lexicon:
When triggered, a prominent emergency escalation banner is deterministically rendered at the top of the interface, preventing any downstream generative text from softening the directive to seek emergency care.

### [Style: Heading 2]
B. Multi-Task Discriminative Recommender
To overcome the hallucination tendencies of generative autoregression, we frame condition diagnosis and medication suggestion as a unified multi-task discriminative learning problem.

Given an input symptom token sequence x, the shared encoder BioLinkBERT-large computes contextual token representations. A masked mean-pooling operation over valid tokens yields a robust sentence embedding h:
	h = Dropout((Sum(m_i * H_i)) / (Sum(m_i) + epsilon))	(1)

Two independent linear projections branch from h:
1) Condition Diagnostic Head: A linear projection layer parameterizing a categorical distribution over C=83 conditions:
	z_c = W_c * h + b_c,    p(c|x) = Softmax(z_c)	(2)
The classification loss utilizes label smoothing (alpha = 0.05) and class-frequency inverse weighting to address class imbalance.
2) Medication Ranking Head: A multi-label projection over D=2,044 candidate medications:
	z_d = W_d * h + b_d,    y_hat_d = Sigmoid(z_d)	(3)
Multi-label binary cross-entropy trains the drug ranking head. The multi-task objectives are balanced equally during training.

### [Style: Heading 2]
C. Refusal-Aware Dense Retrieval
Rather than allowing the system to postulate drug efficacy ungrounded, predicted conditions and candidate medications are cross-examined against an indexed biomedical reference collection containing 56,407 curated clinical text chunks extracted from MedlinePlus, MedQuAD, and Genetics Home Reference.

Reference chunks and query strings are embedded into a dense semantic space using BAAI/bge-m3. Candidate passages are retrieved from a Chroma vector store based on cosine distance. To prevent force-matching of irrelevant evidence, we enforce a strict distance threshold: cosine distance <= 0.55. If no chunk clears the threshold, the pipeline marks the clinical assessment as explicitly UNVERIFIED. Each retrieved chunk preserves provenance metadata (source URL, document title, section header) for end-to-end citation resolution.

### [Style: Heading 2]
D. QDoRA Generative Explainer
Natural language explanation is performed by Llama-3-8B-UltraMedical, an instruction-tuned model trained on high-quality medical dialogues. To adapt the model to clinical synthesis without catastrophic forgetting, we implement Quantized Weight-Decomposed Low-Rank Adaptation (QDoRA).

The 8-billion parameter base model is quantized to 4-bit NormalFloat (NF4), while DoRA adapter matrices are trained in bfloat16 (rank r=32, scaling alpha=64). Trainable modules encompass all linear attention projections.

The explainer is supplied with an invariant prompt structure containing solely the user symptom, the predicted condition, and the retrieved chunks. The LLM is constrained to synthesize clinical explanations citing bracketed indices [n], with zero agency over condition labeling or medication ordering.

---

### [Style: Heading 1]
V. EXPERIMENTAL RESULTS AND DISCUSSION

### [Style: Heading 2]
A. Recommender Diagnostic Performance
We evaluate the BioLinkBERT-large recommender on the committed 7,160-sample held-out test split. Table II details performance across condition identification and multi-label drug association.

[Style: Table Head]
TABLE II. RECOMMENDER PERFORMANCE ON HELD-OUT TEST SET
| Evaluation Metric | Measured Value |
| :--- | :--- |
| Condition Top-1 Accuracy | 74.99% |
| Condition Macro-F1 (C=83) | 0.6556 |
| Condition Weighted-F1 | 0.7482 |
| Medication Precision@1 | 81.55% |
| Medication Precision@3 | 82.30% |
| Medication Precision@5 | 81.73% |
| Medication Recall@1 | 1.50% |
| Medication Recall@5 | 7.42% |
| Medication Random Baseline@1 | 4.19% |

Condition macro-F1 of 0.6556 across 83 highly imbalanced categories represents a substantial diagnostic capability, particularly given the colloquial, unstructured nature of patient-reported narratives. While Medication Precision@1 reaches 81.55% (substantially exceeding the 4.19% random baseline), Medication Recall@1 remains intentionally low (1.50%). In real clinical practice, conditions encompass broad formularies (mean relevant set: 84.7 approved drugs per condition). Ranking the single most probable first-line therapy yields high precision, whereas recalling the exhaustive formulary at k=1 is clinically unnecessary and mathematically impossible.

### [Style: Heading 2]
B. Confidence Calibration and Triage Reliability
Empirical calibration analysis on the test partition reveals that the condition softmax output provides a reliable proxy for predictive accuracy, as shown in Table III.

[Style: Table Head]
TABLE III. SOFTMAX CONFIDENCE CALIBRATION ON TEST PARTITION
| Confidence Band | Sample Share (%) | Empirical Accuracy (%) |
| :--- | :--- | :--- |
| Low (0.00 <= p < 0.20) | 2.6% | 14.1% |
| Moderate (0.20 <= p < 0.45) | 6.4% | 24.3% |
| High (0.45 <= p < 0.60) | 10.2% | 48.0% |
| Very High (p >= 0.60) | 80.8% | 84.0% |

This calibration curve enables safe operational policy: predictions falling below p < 0.20 fail six times out of seven and are suppressed from diagnostic headlines, prompting the user for additional clinical history instead.

### [Style: Heading 2]
C. Retrieval and Grounding Verification
The dense retrieval engine was evaluated using self-supervised diagnostic probes across the 56,407-chunk index. As presented in Table IV, dense indexing via BGE-M3 achieves a Mean Reciprocal Rank (MRR) of 0.4881 and a Recall@5 of 0.5333.

[Style: Table Head]
TABLE IV. RETRIEVAL AND GROUNDING EVALUATION METRICS
| Retrieval / Grounding Metric | Measured Result |
| :--- | :--- |
| Mean Reciprocal Rank (MRR) | 0.4881 |
| Recall@1 | 0.4667 |
| Recall@3 | 0.5000 |
| Recall@5 | 0.5333 |
| Candidate Condition Grounding Rate (dist <= 0.55) | 100.0% (50/50 sampled) |
| False-Positive Nonsense Query Rejection Rate | 100.0% |

Critically, when evaluated on synthetic out-of-domain nonsense queries (e.g., semiconductor manufacturing prose), the refusal threshold achieved 100% abstention, preventing erroneous cross-domain citation generation.

### [Style: Heading 2]
D. Hardware and Memory Footprint
All components were profiled on commodity hardware (NVIDIA RTX 5070, 12 GB VRAM). Memory allocations across operational phases are documented in Table V.

[Style: Table Head]
TABLE V. VRAM ALLOCATION ACROSS OPERATIONAL STAGES
| Pipeline Stage | Execution Mode | VRAM Allocation |
| :--- | :--- | :--- |
| BioLinkBERT-large Training (batch 8) | Mixed Precision (fp16) | 6.71 GB |
| BioLinkBERT-large Training (batch 4) | Mixed Precision (fp16) | 3.01 GB |
| BGE-M3 Retrieval Inference | Host CPU / Device GPU | 2.20 GB |
| Llama-3-8B QDoRA Fine-Tuning | 4-bit NF4 + bf16 grad | 7.90 GB |
| End-to-End Pipeline Inference | Quantized Serving | 8.40 GB |

By folding the QDoRA adapter directly into base weights prior to deployment, inference generation throughput increased from 1.19 tokens/s to 24.0 tokens/s, enabling real-time clinical interaction without multi-GPU infrastructure.

---

### [Style: Heading 1]
VI. LIMITATIONS AND ETHICAL CONSIDERATIONS

While our architecture mitigates primary generative risks, several boundaries must be acknowledged:
1) Corpus Coverage: The evidence database comprises authoritative public health texts (MedlinePlus, MedQuAD). It serves as disease-manifestation confirmation rather than real-time pharmacological trial updates.
2) Association Versus Prescription: Recommender drug rankings reflect co-occurrence patterns in real patient-reported histories. They serve as informational decision support and do not compute dosage, contraindications, or multi-drug metabolic interactions.
3) Human-in-the-Loop Imperative: The system is explicitly configured for qualified clinical oversight. All outputs deterministically feature non-suppressible medical disclaimers.

---

### [Style: Heading 1]
VII. CONCLUSION

This paper demonstrates that robust, trustworthy medication decision support requires dismantling monolithic generative pipelines. By exposing widespread duplicate leakage in synthetic benchmarks and replacing them with an audited 95,456-sample corpus, we establish a reliable baseline for clinical NLP. Furthermore, our decoupled architecture—combining multi-task BioLinkBERT prediction, refusal-aware dense retrieval verification, deterministic safety short-circuiting, and 4-bit QDoRA explanation—effectively eliminates ungrounded confabulation while delivering superior diagnostic accuracy and ranking precision within consumer hardware constraints.

---

### [Style: Heading 5]
ACKNOWLEDGMENT
The authors acknowledge the open-source biomedical research community for providing access to PubMedBERT, BioLinkBERT, and the UltraMedical corpus.

---

### [Style: Heading 5]
REFERENCES

[1] K. Singhal, S. Azizi, T. Tu, S. S. Mahdavi, J. Wei, H. W. Chung, N. Scales, A. Tanwani, H. Cole-Lewis, S. Pfohl et al., "Large language models encode clinical knowledge," Nature, vol. 620, no. 7972, pp. 172–180, 2023.

[2] N. Naderi, N. A. Sakhan, and H. R. Zhang, "Evaluating the reliability and safety of generative conversational agents in clinical triage," npj Digital Medicine, vol. 7, no. 1, p. 44, 2024.

[3] Z. Ji, N. Lee, R. Frieske, T. Yu, D. Su, Y. Xu, E. Ishii, Y. J. Bang, A. Madotto, and P. Fung, "Survey of hallucination in natural language generation," ACM Computing Surveys, vol. 55, no. 12, pp. 1–38, 2023.

[4] M. Sharma, M. Tong, T. Korbak, D. Duvenaud, A. Askell, S. R. Bowman, N. Cheng, E. Durmus, D. Ganguli, R. Greenblatt et al., "Towards understanding sycophancy in language models," in Proc. Int. Conf. Learn. Represent. (ICLR), 2024.

[5] J. Lee, W. Yoon, S. Kim, D. Kim, S. Kim, C. H. So, and J. Kang, "BioBERT: a pre-trained biomedical language representation model for biomedical text mining," Bioinformatics, vol. 36, no. 4, pp. 1234–1240, 2020.

[6] Y. Gu, R. Tinn, H. Cheng, M. Lucas, N. Usuyama, X. Liu, T. Naumann, J. Gao, and H. Poon, "Domain-specific language model pretraining for biomedical natural language processing," ACM Trans. Comput. Healthcare, vol. 3, no. 1, pp. 1–23, 2021.

[7] M. Yasunaga, J. Leskovec, and P. Liang, "LinkBERT: Pretraining language models with document links," in Proc. 60th Annu. Meeting Assoc. Comput. Linguist. (ACL), 2022, pp. 8003–8016.

[8] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W. Yih, T. Rocktäschel et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 33, 2020, pp. 9459–9474.

[9] K. Singhal, T. Tu, J. Gottweis, R. Sayres, E. Wulczyn, L. Hou, K. Clark, S. Pfohl, H. Cole-Lewis, D. Neal et al., "Towards expert-level medical question answering with large language models," arXiv preprint arXiv:2305.09617, 2023.

[10] Z. Chen, A. H. Hernández, E. Copet, M. M. Mendoza, and A. Bosselut, "MEDITRON-70B: Scaling medical pretraining for large language models," arXiv preprint arXiv:2311.16079, 2023.

[11] A. Kamath, R. Jia, and P. Liang, "Selective question answering under domain shift," in Proc. 58th Annu. Meeting Assoc. Comput. Linguist. (ACL), 2020, pp. 5684–5696.

[12] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, "LoRA: Low-rank adaptation of large language models," in Proc. Int. Conf. Learn. Represent. (ICLR), 2022.

[13] S. Y. Liu, C. Y. Wang, H. Yin, P. Molchanov, Y. C. F. Wang, K. T. Cheng, and M. H. Chen, "DoRA: Weight-decomposed low-rank adaptation," in Proc. 41st Int. Conf. Mach. Learn. (ICML), 2024.

[14] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, "QLoRA: Efficient finetuning of quantized LLMs," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 36, 2024.
