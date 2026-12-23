

\# API Contracts — Autonomous Scientific Discovery Agent



\## 1. Shared Research State



\*\*File:\*\* `backend/agents/state.py`



The `ResearchState` TypedDict is the shared state used by all research agents and the LangGraph orchestrator.



\### Main fields



| Field | Type | Purpose |

|---|---|---|

| research\_id | str | Unique research run identifier |

| research\_question | str | User's research question |

| status | str | queued, running, completed, failed |

| current\_step | str | Current workflow stage |

| papers | list\[PaperRecord] | Retrieved research papers |

| literature\_notes | list\[LiteratureNote] | Structured literature reviews |

| hypotheses | list\[Hypothesis] | Generated hypotheses |

| experiment\_results | list\[ExperimentResult] | Experiment outputs |

| critic\_reports | list\[CriticReport] | Quality review reports |

| errors | list\[str] | Workflow errors |

| final\_report | str (optional) | Synthesized Markdown report |



List fields use `operator.add` reducers to accumulate results in the graph.



Use `create\_initial\_state(research\_id, research\_question, max\_retries=2)` to initialize a run.



\## 2. Literature Reviewer



\*\*File:\*\* `backend/agents/literature\_reviewer.py`



\### Input

\- A `PaperRecord` containing paper ID, title, source, URL and abstract.

\- An injected `extract\_review` callable that extracts structured review data.



\### Output

`LiteratureReviewOutput`:

\- paper\_id

\- research\_question

\- methods

\- dataset

\- findings

\- limitations

\- evidence



\### Validation

\- Required text fields must not be empty.

\- Evidence must belong to the reviewed paper.

\- Evidence text must match the supplied abstract.

\- A mismatched paper ID or unsupported passage is rejected.



\### Public function

`review\_paper(paper, extract\_review)`



\## 3. Hypothesis Generator



\*\*File:\*\* `backend/agents/hypothesis\_generator.py`



\### Input

A collection of validated `LiteratureNote` records and an injected `extract\_hypothesis` callable.



\### Output

`HypothesisOutput` containing:

\- hypothesis\_id

\- research\_question

\- statement

\- rationale

\- independent\_variables

\- dependent\_variable

\- control\_variables

\- methodology

\- baseline

\- evaluation\_metrics

\- supporting\_paper\_ids

\- evidence

\- status



\### Validation

\- Required fields and lists must be populated.

\- Supporting paper IDs must exist in the supplied literature.

\- Supporting literature must contain evidence.

\- Evidence passage IDs and text must match their source notes.

\- Unsupported or fabricated evidence is rejected.



\### Public function

`generate\_hypothesis(literature\_notes, extract\_hypothesis)`



\## 4. RAG and Evidence Retrieval



\*\*Files:\*\*

\- `backend/rag/retriever.py`

\- `backend/rag/prompts.py`



\### Search function contract



The retriever accepts an injected search function:



`search\_fn(query, top\_k, paper\_ids)`



It must return a sequence of passage dictionaries containing:

\- paper\_id

\- passage\_id

\- text

\- score (optional)



\### Main functions

\- `normalize\_query(query)`

\- `build\_retrieval\_queries(research\_question)`

\- `retrieve\_evidence(search\_fn, query, top\_k, paper\_ids=None)`

\- `retrieve\_for\_research(search\_fn, queries, top\_k, paper\_ids=None)`

\- `assemble\_context(passages, max\_chars=...)`

\- `evaluate\_retrieval(retrieved, relevant\_passage\_ids, k=...)`



\### Retrieval evaluation

\- Precision@K

\- Recall@K

\- Mean Reciprocal Rank (MRR)



\### Evidence rules

Prompts require source-grounded claims, paper and passage citations, explicit uncertainty, and no fabricated references.



The vector-store implementation is supplied through the search function interface; this module does not own database storage.



\## 5. Critic Agent



\*\*File:\*\* `backend/agents/critic\_agent.py`



\### Input

\- A hypothesis.

\- Its corresponding `ExperimentResult`.

\- Expected evaluation metrics and optional claims to review.



\### Output

`CriticOutput` with:

\- experiment\_id

\- decision: pass, warning, or fail

\- reasons

\- metric\_assessment

\- statistical\_assessment

\- leakage\_assessment

\- unsupported\_claims



\### Review checks

\- Hypothesis and experiment IDs match.

\- Metrics are present and numerically valid.

\- Confidence intervals have valid bounds.

\- P-values are between 0 and 1.

\- Effect sizes are finite.

\- Missing statistical reporting is flagged.

\- Data leakage flags cause failure.

\- Unsupported conclusions are flagged.



\### Public function

`run\_critic\_agent(...)`



\## 6. Synthesis Agent



\*\*File:\*\* `backend/agents/synthesis\_agent.py`



\### Input

A completed or partially completed `ResearchState`.



\### Output

A Markdown research report containing:

\- Abstract

\- Introduction

\- Methodology

\- Results

\- Discussion

\- Limitations

\- References

\- Evidence gaps



\### Rules

\- Uses available research evidence and experiment results.

\- Does not invent experiment outcomes.

\- Identifies missing evidence and experiments not run.

\- Preserves paper and passage citations where available.



\### Public functions

\- `synthesize\_research(state)`

\- `run\_synthesis\_agent(state)`



\## 7. LangGraph Orchestrator



\*\*File:\*\* `backend/agents/orchestrator.py`



\### Workflow



1\. Initialize research state.

2\. Literature review.

3\. Hypothesis generation.

4\. Experiment execution.

5\. Critic review.

6\. Research synthesis.

7\. Complete or mark the workflow failed.



\### Optional injected agent callbacks



`build\_research\_graph(agent\_functions=None, timeout\_seconds=None)`



Supported callback keys:

\- `literature\_review`

\- `hypothesis\_generation`

\- `experiment\_execution`



Each callback receives the current `ResearchState` and returns a state-update dictionary.



\### Reliability

\- Retry handling with configurable maximum retries.

\- Optional timeout for retryable nodes.

\- Failure status and error recording.

\- LangGraph `MemorySaver` checkpointing.



\*\*Important:\*\* A thread timeout does not terminate the underlying worker. Untrusted or long-running experiment execution requires process-level isolation.



\## 8. Statistical Evaluation



\*\*File:\*\* `backend/evaluation/statistical\_tests.py`



Available functions:

\- `mean\_confidence\_interval(sample, confidence\_level=...)`

\- `cohens\_d(sample\_a, sample\_b)`

\- `independent\_t\_test(sample\_a, sample\_b, confidence\_level=...)`

\- `paired\_t\_test(before, after, confidence\_level=...)`

\- `two\_proportion\_z\_test(success\_a, total\_a, success\_b, total\_b)`



These functions return statistical results including relevant test statistics, p-values, confidence intervals and effect sizes.



\## 9. Integration Boundaries



\- Literature extraction and hypothesis extraction are injected callables; an LLM provider is not hard-coded.

\- RAG retrieval depends on the injected search function.

\- Experiment execution is supplied through the orchestrator callback.

\- Database, vector-store persistence, paper ingestion and sandbox implementation are separate integration responsibilities.

\- The current contracts define interfaces; they do not claim that external services are already connected.



\## 10. Testing



Run the project test suite from the repository root:



```powershell

python -m pytest -v

```



Tests cover state initialization, agent validation, evidence grounding, retrieval, orchestration, statistical evaluation, and synthesis.
