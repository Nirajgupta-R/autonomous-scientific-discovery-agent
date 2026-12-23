

\# Evaluation Strategy — Autonomous Scientific Discovery Agent



\## 1. Purpose



This document describes how the AI research agents, evidence retrieval, statistical evaluation, and research synthesis are tested.



The goal is to ensure that research outputs are traceable, statistically responsible, and do not contain unsupported claims.



\## 2. Test Environment



\- Python: 3.11+

\- Test framework: pytest

\- Validation: Pydantic

\- Workflow: LangGraph

\- Statistical libraries: SciPy and Statsmodels



Run all tests from the project root:



```powershell

python -m pytest -v

```



Run a specific test module:



```powershell

python -m pytest tests/test\_evaluation.py -v

```



\## 3. Agent Evaluation



\### Literature Reviewer



Checks:

\- Valid structured review output.

\- Correct paper ID.

\- Non-empty findings and limitations.

\- Evidence passages belong to the correct paper.

\- Evidence text is supported by the supplied abstract.



Expected behavior: reject mismatched or unsupported evidence.



\### Hypothesis Generator



Checks:

\- Required hypothesis fields are present.

\- Independent, dependent, and control variables are specified.

\- Methodology, baseline, and evaluation metrics are defined.

\- Supporting papers exist in the literature notes.

\- Evidence passages match their source notes.



Expected behavior: reject hypotheses with unsupported source references or fabricated evidence.



\### Critic Agent



Checks:

\- Experiment and hypothesis identifiers match.

\- Evaluation metrics are available and valid.

\- Confidence intervals have valid bounds.

\- P-values lie between 0 and 1.

\- Effect sizes are finite.

\- Missing statistical reporting is flagged.

\- Data leakage flags result in failure.

\- Unsupported conclusions are reported.



Decision levels:



| Decision | Meaning |

|---|---|

| pass | No critical issues detected |

| warning | Missing or incomplete evidence/statistics |

| fail | Critical validation issue or data leakage |



\### Synthesis Agent



Checks:

\- Required report sections are generated.

\- Available paper and passage citations are preserved.

\- Completed experiment results are reported.

\- Missing experiments and evidence gaps are explicitly identified.

\- Unavailable results are not invented.



\## 4. Retrieval Evaluation



The RAG retriever supports the following metrics:



\### Precision@K



Measures the fraction of retrieved passages that are relevant within the top K results.



\\\[

Precision@K = \\frac{\\text{Relevant retrieved passages}}{K}

\\]



\### Recall@K



Measures the fraction of all relevant passages retrieved within the top K results.



\\\[

Recall@K = \\frac{\\text{Relevant retrieved passages}}{\\text{Total relevant passages}}

\\]



\### Mean Reciprocal Rank (MRR)



Measures how highly the first relevant passage appears.



\\\[

MRR = \\frac{1}{N}\\sum\_{i=1}^{N}\\frac{1}{rank\_i}

\\]



A higher score indicates better retrieval quality.



\## 5. Statistical Evaluation



The statistical module provides the following methods:



| Method | Purpose |

|---|---|

| Mean confidence interval | Estimate uncertainty around a sample mean |

| Cohen's d | Measure standardized difference between two groups |

| Independent t-test | Compare means of independent groups using Welch's test |

| Paired t-test | Compare paired observations |

| Two-proportion z-test | Compare proportions between two groups |



\### Interpretation guidelines



\- Use a significance level such as 0.05 when appropriate.

\- Report p-values together with effect sizes and confidence intervals.

\- Statistical significance does not automatically imply practical significance.

\- Select tests based on study design and data assumptions.

\- Avoid interpreting observational associations as causal effects without suitable assumptions and methods.



\## 6. Orchestration Evaluation



The orchestrator is tested for:



\- Successful workflow initialization.

\- Correct stage ordering.

\- Agent callback execution.

\- Retry behavior after errors.

\- Failure handling after retries are exhausted.

\- Timeout validation.

\- Checkpoint persistence and retrieval.

\- Final report generation.



A failed stage should not silently produce a successful research result.



\## 7. Evidence and Reliability Requirements



A reliable research result should:



1\. Preserve paper IDs and passage IDs.

2\. Separate source findings from generated interpretation.

3\. Identify missing or conflicting evidence.

4\. Avoid fabricated citations and experimental results.

5\. Report statistical uncertainty where available.

6\. Identify data leakage and unsupported claims.

7\. Mark experiments that were not executed.



\## 8. Current Limitations



\- Agent extraction functions use injected callables; a production LLM provider is not hard-coded.

\- Retrieval evaluation depends on a supplied set of relevant passage IDs.

\- Actual retrieval quality depends on the integrated embedding model and vector store.

\- Statistical tests require suitable input data and assumptions.

\- Thread-based timeouts do not terminate running worker functions.

\- End-to-end evaluation with external ingestion, persistent vector storage, and isolated experiment execution requires integration testing.



\## 9. Test Coverage Scope



The automated test suite includes tests for:



\- Shared state and workflow orchestration.

\- Literature review validation.

\- Hypothesis evidence validation.

\- RAG query building, retrieval, context assembly, and evaluation.

\- Critic decisions and numerical validation.

\- Synthesis output and evidence gaps.

\- Statistical test calculations.



Run:



```powershell

python -m pytest -v

```



Record the actual test result when running the suite. Do not treat a previous test count as proof that a later code change has passed.
