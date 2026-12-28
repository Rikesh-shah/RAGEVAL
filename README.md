# rag-eval

A small RAG (retrieval-augmented generation) teaching assistant built over the transcripts of an LLM-evaluations course, with **component-level evals** for each stage of the pipeline using [DeepEval](https://github.com/confident-ai/deepeval).

The goal is to measure the retriever and the generator separately, so that when an answer is wrong you can tell whether the right context was never found or the model mishandled good context.

```
question ──► Retriever ──► (optional) Reranker ──► Generator ──► answer
                │                  │                   │
        eval_retriever   eval_retriever_with_reranker  eval_generator
     (recall, precision)    (recall, precision)   (faithfulness, relevancy)
```

---

## Project layout

```
rag-eval/
├── data/                         # 8 course session transcripts (.vtt)
├── chroma_store/                 # persisted Chroma vector store (built on first run)
├── src/
│   ├── retriever.py              # load VTT → chunk → embed → Chroma; build_retriever()
│   ├── reranker.py               # RerankingRetriever: over-retrieve + cross-encoder rerank
│   └── generator.py              # grounded answer generation (LangChain + gpt-4o-mini)
├── evals/
│   ├── eval_retriever.py                 # contextual recall/precision, base retriever
│   ├── eval_retriever_with_reranker.py   # same metrics, reranked retriever
│   └── eval_generator.py                 # faithfulness + answer relevancy
├── goldens/
│   ├── retriever_goldens.json            # hand-reviewed: query + ideal_answer + source
│   ├── retriever_deepeval_goldens.json   # synthetic drafts from DeepEval's Synthesizer
│   ├── faithfulness_dataset.json         # query + ideal_context (chunk text) + source_sessions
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
uv run python -m evals.eval_generator
```

| Instead of | Use | Why |
|---|---|---|
| `python evals/eval_generator.py` | `python -m evals.eval_generator` | Running a file puts `evals/` on the import path, so `from src...` fails with `ModuleNotFoundError` |
| `python -m evals.eval_generator.py` | `python -m evals.eval_generator` | `-m` takes a module name, not a file path |
| `source .venv/bin/activate` then `python ...` in separate shells | `uv run python ...` | Activation doesn't carry over between separate shell invocations |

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

`gpt-4o-mini` at `temperature=0`, with a **faithfulness-first** prompt:

- Use only the provided context, with no outside knowledge.
- Don't strengthen or overstate claims. For example, "different" must not become "separate methods".
- The context is an informal lecture transcript, so synthesize and rephrase. Don't require the question's exact wording to appear.
- Abstain **only** if the context has nothing relevant. With partial information, answer with what is there.
- When abstaining, say exactly: *"I don't have enough information in the course material to answer that."*
- Answer directly in the first sentence, with at most one or two supporting examples.

```bash
uv run python -m src.generator     # smoke test with a one-line context
```

---

## Evals

All evals use DeepEval's `evaluate()` with an LLM judge and a pass threshold of **0.7**.

### Retriever evals

| Script | Retriever | Golden set | Judge |
|---|---|---|---|
| `evals/eval_retriever.py` | base vector search | `retriever_goldens.json` | `gpt-4.1-mini` |
| `evals/eval_retriever_with_reranker.py` | `RerankingRetriever` | `retriever_goldens.json` | `gpt-4.1-mini` |

The metrics are:

- **Contextual Recall:** did the retrieved chunks contain everything needed to produce the `ideal_answer`? A low score means something was missed.
- **Contextual Precision:** are the relevant chunks ranked above the irrelevant ones? A low score means the ranking is poor.

The generator isn't run here. `actual_output` is a placeholder, because these metrics only read `retrieval_context` and `expected_output`.

### Generator eval

`evals/eval_generator.py` isolates the generator by giving it **known-good context** (`ideal_context` from `faithfulness_dataset.json`) instead of retrieved context, so retrieval errors can't affect the score.

- **Faithfulness:** split the answer into claims and check each against the context. This catches hallucination and overstated claims.
- **Answer Relevancy:** does the answer actually address the question? This catches evasive or off-topic answers, and **unnecessary abstentions**.

Judge model: `gpt-4o-mini`.

#### Results so far (15 cases)

| Prompt version | Faithfulness | Answer Relevancy |
|---|---|---|
| v1: strict "use only the context, abstain if unsure" | 0.94 avg · 15/15 pass | 0.71 avg · 10/15 pass |
| v2: synthesize from partial context, don't overstate, answer directly | 0.93 avg · 15/15 pass | **0.89 avg · 14/15 pass** |

**What changed:** v1 refused whenever the transcript didn't phrase things the way the question did. Answer Relevancy scores a refusal as 0, so 5 cases failed, even though refusing never hurts faithfulness. v2 tells the model to synthesize from informal transcript text and to abstain only when nothing relevant exists. That fixed 4 of the 5 with no loss in faithfulness.

**The remaining failure (case `10`) is a bad golden, not a generator bug.** The question asks whether training on more data always makes an LLM more knowledgeable. Its `ideal_context` holds two session 5 chunks, one introducing the knowledge capability and one about MMLU. Neither answers the question, so abstaining was correct. The real answer is in session 5's TruthfulQA section: models trained on internet data absorb misconceptions, so *"training a big model on more data does not necessarily mean that you have a more knowledgeable LLM"*. The fix is to swap in that chunk, which `export_chroma_chunks.py` can help find.

---

## Golden datasets

| File | Used by | Fields | How it was made |
|---|---|---|---|
| `retriever_goldens.json` | retriever evals | `id`, `query`, `ideal_answer`, `source` | hand-reviewed |
| `retriever_deepeval_goldens.json` | (drafts) | `id`, `query`, `ideal_answer`, `source` | `goldens/goldens_generator.py` using DeepEval's `Synthesizer` (`gpt-4.1-mini`) on 15 random chunks |
| `faithfulness_dataset.json` | generator eval | `id`, `query`, `ideal_context`, `source_sessions` | `ideal_context` hand-picked from stored chunks |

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

## Next steps

- [ ] Record retriever vs. reranker results side by side.
- [ ] Add a refusal test set of questions the course doesn't cover, to check the generator still abstains when it should.
- [ ] End-to-end eval: retriever → reranker → generator on the same goldens.
- [ ] Log `hyperparameters` in `eval_generator.py` (model, prompt version, judge) so runs can be compared.
