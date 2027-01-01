# rag-eval

A small RAG (retrieval-augmented generation) teaching assistant built over the transcripts of an LLM-evaluations course, evaluated at **three levels** (component, pipeline and application) using [DeepEval](https://github.com/confident-ai/deepeval).

Each level answers a different question:

- **Component:** is each building block doing its job on its own? The retriever and generator are tested separately, so when an answer is wrong you can tell whether the right context was never found or the model mishandled good context.
- **Pipeline:** do the retriever and generator work together? Scored with the RAG triad.
- **Application:** is the final answer good as the user sees it? Scored against reference answers for correctness, completeness and style.

```
               ┌───────────────────── RagPipeline ─────────────────────┐
question ──►   Retriever ──► Reranker ──► Generator                     ──► answer
               └───────────────────────────────────────────────────────┘

Level         Script                              Metrics
───────────   ─────────────────────────────────   ───────────────────────────────────────────
component     eval_retriever                      contextual recall, contextual precision
component     eval_retriever_with_reranker        contextual recall, contextual precision
component     eval_generator (ideal context)      faithfulness, answer relevancy
pipeline      eval_rag_pipeline                   RAG triad: contextual relevancy,
                                                  faithfulness, answer relevancy
application   eval_application                    GEval: correctness, completeness, style
```

Together these form the regression suite: after changing a prompt, chunking setting or model, re-run all of them, not just the one you were trying to improve.

---

## Project layout

```
rag-eval/
├── data/                         # 8 course session transcripts (.vtt)
├── chroma_store/                 # persisted Chroma vector store (built on first run)
├── src/
│   ├── retriever.py              # load VTT → chunk → embed → Chroma; build_retriever()
│   ├── reranker.py               # RerankingRetriever: over-retrieve + cross-encoder rerank
│   ├── generator.py              # grounded answer generation (LangChain + gpt-4o-mini)
│   └── rag_pipeline.py           # RagPipeline: reranked retrieval → generation, returns all three triad legs
├── evals/
│   ├── eval_retriever.py                 # contextual recall/precision, base retriever
│   ├── eval_retriever_with_reranker.py   # same metrics, reranked retriever
│   ├── eval_generator.py                 # faithfulness + answer relevancy on ideal context
│   ├── eval_rag_pipeline.py              # RAG triad on the live pipeline
│   └── eval_application.py               # GEval correctness, completeness, style vs. ideal answers
├── goldens/
│   ├── retriever_goldens.json            # hand-reviewed: query + ideal_answer + source
│   ├── retriever_deepeval_goldens.json   # synthetic drafts from DeepEval's Synthesizer
│   ├── faithfulness_dataset.json         # query + ideal_context (chunk text) + source_sessions
│   ├── correctness_goldens.json          # question + ideal_answer + source_session
│   └── goldens_generator.py              # script that produces the synthetic drafts
└── export_chroma_chunks.py       # dump every stored chunk to JSON (for picking ideal_context)
```

---

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
```

The first run of anything that touches the retriever chunks and embeds the transcripts into `chroma_store/`. Later runs reuse the store. Delete the folder to force a rebuild after changing chunking settings.

### Running scripts

Run everything **from the project root, as a module**, so that `src` is importable:

```bash
uv run python -m evals.eval_application
```

| Instead of | Use | Why |
|---|---|---|
| `python evals/eval_generator.py` | `python -m evals.eval_generator` | Running a file puts `evals/` on the import path, so `from src...` fails with `ModuleNotFoundError` |
| `python -m evals.eval_generator.py` | `python -m evals.eval_generator` | `-m` takes a module name, not a file path |
| `source .venv/bin/activate` then `python ...` in separate shells | `uv run python ...` | Activation doesn't carry over between separate shell invocations |

DeepEval prints a full table for every failing case, so a run with many failures can produce 100 KB or more of output. To keep a copy you can read later:

```bash
mkdir -p results
uv run python -m evals.eval_application 2>&1 | tee results/app_eval.txt
```

---

## Pipeline

### 1. Retriever: `src/retriever.py`

- **Load:** reads each `.vtt` transcript, strips the `WEBVTT` header and timestamp lines, and tags each document with its session number.
- **Chunk:** `RecursiveCharacterTextSplitter`, `chunk_size=1000`, `chunk_overlap=150`.
- **Embed:** OpenAI `text-embedding-3-large`, persisted to Chroma.
- **Retrieve:** top `k=3` by similarity.

```bash
uv run python -m src.retriever     # sample query: "what is regression testing?"
```

### 2. Reranker: `src/reranker.py`

A two-stage retriever:

1. **Over-retrieve** `fetch_k=10` candidates with the fast bi-encoder (vector search).
2. **Rerank** each `(query, chunk)` pair with the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`. It is small and runs on CPU, and downloads about 80 MB on first use.
3. **Keep** the best `top_k=5`.

### 3. Generator: `src/generator.py`

`gpt-4o-mini` at `temperature=0`. The current prompt (v3) tells the model to:

- Use only the provided context, with no outside knowledge.
- Answer thoroughly: identify every part of the question and cover each one with all the relevant points the context provides.
- For multi-part questions or multi-component concepts, address all of them rather than stopping at the first.
- Not pad the answer or repeat itself to seem more complete.
- When the context isn't enough, say exactly: *"I don't have enough information in the course material to answer that."*

See [Generator prompt history](#generator-prompt-history) for how it got here.

```bash
uv run python -m src.generator     # smoke test with a one-line context
```

### 4. Full pipeline: `src/rag_pipeline.py`

`RagPipeline` loads the vector store and the reranker model once, then for each query runs **retrieve → rerank → generate** and returns a dict with all three legs of the RAG triad:

```python
{"query": ..., "context": [chunk_text, ...], "answer": ...}
```

The pipeline and application evals both use it.

```bash
uv run python -m src.rag_pipeline  # sample query about drift, prints answer + context chunks
```

---

## Evals

All evals use DeepEval's `evaluate()` with an LLM judge and a pass threshold of **0.7**.

### Component level: retriever

| Script | Retriever | Golden set | Judge |
|---|---|---|---|
| `evals/eval_retriever.py` | base vector search | `retriever_goldens.json` | `gpt-4.1-mini` |
| `evals/eval_retriever_with_reranker.py` | `RerankingRetriever` | `retriever_goldens.json` | `gpt-4.1-mini` |

- **Contextual Recall:** did the retrieved chunks contain everything needed to produce the `ideal_answer`? A low score means something was missed.
- **Contextual Precision:** are the relevant chunks ranked above the irrelevant ones? A low score means the ranking is poor.

The generator isn't run here. `actual_output` is a placeholder, because these metrics only read `retrieval_context` and `expected_output`.

### Component level: generator

`evals/eval_generator.py` isolates the generator by giving it **known-good context** (`ideal_context` from `faithfulness_dataset.json`) instead of retrieved context, so retrieval errors can't affect the score.

- **Faithfulness:** split the answer into claims and check each against the context. This catches hallucination and overstated claims.
- **Answer Relevancy:** does the answer actually address the question? This catches evasive or off-topic answers, and **unnecessary abstentions**.

Judge model: `gpt-4o-mini`. Results are under [Generator prompt history](#generator-prompt-history).

### Pipeline level: RAG triad

`evals/eval_rag_pipeline.py` runs the live `RagPipeline` on the queries from `faithfulness_dataset.json`. This time the context comes from the retriever rather than from the golden, and each case is scored on the three legs of the RAG triad:

| Metric | Compares | Catches |
|---|---|---|
| **Contextual Relevancy** | query ↔ retrieved context | the retriever bringing back off-topic chunks |
| **Faithfulness** | answer ↔ retrieved context | the generator making claims the context doesn't support |
| **Answer Relevancy** | answer ↔ query | answers that don't address the question, including unnecessary refusals |

No reference answer is needed, so this eval can also run on unlabelled production queries. Judge model: `gpt-4o-mini`.

### Application level: GEval against reference answers

`evals/eval_application.py` runs the live `RagPipeline` on `correctness_goldens.json` and scores the final answer with three custom [GEval](https://deepeval.com/docs/metrics-llm-evals) metrics. Each metric has explicit evaluation steps and a score **rubric**. Judge model: `gpt-4o-mini`.

| Metric | Inputs | Measures | Deliberately ignores |
|---|---|---|---|
| **correctness** | input, actual output, expected output | whether the answer states anything false or contradicts the reference | missing detail: a correct but short answer should score 9–10 |
| **completeness** | input, actual output, expected output | how many of the reference's key points the answer covers | whether those points are stated correctly, and extra information |
| **Style** | input, actual output (**no reference**) | intuitive, conversational teaching prose that explains ideas before jargon | correctness, completeness and length |

Correctness and completeness are kept as **separate metrics on purpose**. With one combined metric, a short but accurate answer and a detailed but wrong one can get the same score, and you can't tell which problem you have.

#### Results so far (15 cases)

| Run | Change | Correctness | Completeness | Style |
|---|---|---|---|---|
| 1 | correctness only, evaluation steps without a rubric | 0.66 · 9/15 | – | – |
| 2 | added a 0–10 rubric to correctness | 0.83 · 14/15 | – | – |
| 3 | added completeness metric | 0.83 · 14/15 | 0.68 · 4/15 | – |
| 4 | generator prompt v2 → v3 ("answer thoroughly") | 0.87 · 14/15 | 0.76 · 14/15 | – |
| 5 | added Style metric | 0.87 · 14/15 | 0.75 · 14/15 | 0.53 · 3/15 |

Each cell is the average score · cases passing. Run 2 was repeated and gave identical results, so the rubric's scores are stable from run to run.

**What each run showed:**

- **Run 1: the judge ignored "don't penalize omissions".** In 5 of the 6 failures the judge's reason said the answer was correct with no contradictions, then marked it down for missing details. A plain-language instruction wasn't enough for `gpt-4o-mini`.
- **Run 2: a rubric fixed it.** Pinning "all claims correct, brevity is fine" to the 9–10 band made the judge follow the rule. The only remaining failure, case 7, is a real one: the pipeline listed six risk categories where the course defines three (quality, safety, operations).
- **Run 3: completeness caught the generator's brevity rule.** The v2 prompt said "keep supporting detail tight, at most one or two examples", while the ideal answers include trade-offs and limitations. Almost every score fell in the rubric's middle band (0.59–0.70), just under the threshold.
- **Run 4: a thoroughness prompt fixed completeness** (4/15 → 14/15), and correctness went up slightly, so the longer answers didn't add errors.
- **Run 5: Style caught a side effect of run 4.** The "cover every part" rules pushed the model into bold-heading numbered lists, and every failing Style reason cites a list format or formal tone. The next fix is to add voice rules to the generator prompt (conversational prose, intuition before terms), then check that completeness holds.

**About case 7:** in run 4 the answer ends with "these categories are organized into three main areas: application quality, safety, and operations", but the completeness judge still said it didn't mention the three-category structure. `gpt-4o-mini` seems to react to the six-item list and miss the closing sentence. Try a stronger judge (e.g. `gpt-4o`) on this case before treating it as a pipeline failure.

---

## Generator prompt history

| Version | Prompt | Measured by | Results |
|---|---|---|---|
| v1 | strict "use only the context, abstain if unsure" | `eval_generator` | faithfulness 0.94 · 15/15, answer relevancy 0.71 · 10/15 |
| v2 | synthesize from partial context, don't overstate, answer directly, keep detail tight | `eval_generator` | faithfulness 0.93 · 15/15, answer relevancy **0.89 · 14/15** |
| v2 | same | `eval_application` | completeness 0.68 · 4/15 |
| v3 | answer thoroughly, cover every part, don't pad | `eval_application` | completeness **0.76 · 14/15**, style 0.53 · 3/15 |

**v1 → v2:** v1 refused whenever the transcript didn't phrase things the way the question did. Answer Relevancy scores a refusal as 0, so 5 cases failed, even though refusing never hurts faithfulness. v2 told the model to synthesize from informal transcript text and to abstain only when nothing relevant exists. That fixed 4 of the 5 with no loss in faithfulness.

The remaining v2 failure (case `10`) is a bad golden, not a generator bug. The question asks whether training on more data always makes an LLM more knowledgeable. Its `ideal_context` holds two session 5 chunks, one introducing the knowledge capability and one about MMLU. Neither answers the question, so abstaining was correct. The real answer is in session 5's TruthfulQA section: models trained on internet data absorb misconceptions, so *"training a big model on more data does not necessarily mean that you have a more knowledgeable LLM"*. The fix is to swap in that chunk, which `export_chroma_chunks.py` can help find.

**v2 → v3:** v3 replaced the brevity rule to fix completeness, but it also dropped three v2 rules that fixed the v1 failures:

- don't strengthen or overstate claims
- the context is an informal transcript, so synthesize rather than expect the question's exact wording
- abstain only if the context has *nothing* relevant, and answer with partial information otherwise

**`eval_generator` and `eval_rag_pipeline` have not been re-run on v3**, so any faithfulness or false-refusal regression wouldn't show up yet. The v3 abstain rule ("not enough information") is a lower bar for refusing than v2's ("nothing relevant").

---

## Golden datasets

| File | Used by | Fields | How it was made |
|---|---|---|---|
| `retriever_goldens.json` | retriever evals | `id`, `query`, `ideal_answer`, `source` | hand-reviewed |
| `retriever_deepeval_goldens.json` | (drafts) | `id`, `query`, `ideal_answer`, `source` | `goldens/goldens_generator.py` using DeepEval's `Synthesizer` (`gpt-4.1-mini`) on 15 random chunks |
| `faithfulness_dataset.json` | generator eval, pipeline eval (queries only) | `id`, `query`, `ideal_context`, `source_sessions` | `ideal_context` hand-picked from stored chunks |
| `correctness_goldens.json` | application eval | `id`, `question`, `ideal_answer`, `source_session` | 15 hand-written reference answers |

Synthetic goldens are **drafts**. Review each one for grounding, padding and leading questions before using it, and fill in `source`, which the Synthesizer doesn't know.

To browse every stored chunk when picking `ideal_context`:

```bash
uv run python export_chroma_chunks.py   # writes chunks_dump.json, sorted by session
```

---

## Lessons so far

- **Evaluate components separately.** Feeding the generator ideal context gives a clean signal about generation quality that retrieval errors can't confuse.
- **Faithfulness and relevancy pull in opposite directions.** A model that always refuses is perfectly faithful and useless. You need both metrics to see the trade-off.
- **Check the golden before blaming the model.** When a well-behaved model fails, the golden's context may simply not contain the answer.
- **Prompt wording for the data type matters.** Telling the model the context is an informal transcript, and that it should synthesize rather than match wording, removed most false refusals.
- **Read the judge's reasons, not just the scores.** Run 1's failures looked like wrong answers until the reasons showed the judge was penalizing brevity against its own instructions.
- **Give GEval a rubric.** Evaluation steps alone let `gpt-4o-mini` fall back on "how similar is this to the reference?". Score bands with concrete outcomes made it follow the rules.
- **One metric per property.** Correctness, completeness and style each caught a different problem, and fixing one exposed the next.
- **Every prompt fix has side effects.** The thoroughness rule fixed completeness and broke style, and may have affected faithfulness. Re-run the whole suite after each change.

## Next steps

- [ ] Add voice rules to the generator prompt (conversational prose, no bold lists, intuition before terms), then re-run all three application metrics.
- [ ] Restore the three v2 rules (no overstating, synthesize from transcript, abstain only if nothing relevant) alongside the v3 thoroughness rules.
- [ ] Re-run `eval_generator` and `eval_rag_pipeline` on the current prompt and record the results here.
- [ ] Re-check case 7 with `gpt-4o` as the judge.
- [ ] Switch `LLMTestCaseParams` to `SingleTurnParams` in `eval_application.py` (deprecated in DeepEval).
- [ ] Fix the `ideal_context` for case `10` in `faithfulness_dataset.json`.
- [ ] Record retriever vs. reranker results side by side.
- [ ] Add a refusal test set of questions the course doesn't cover, to check the generator still abstains when it should.
- [ ] Log `hyperparameters` in each eval (model, prompt version, judge) so runs can be compared.
