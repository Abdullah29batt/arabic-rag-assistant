# arabic-rag-assistant

A bilingual (Arabic and English) assistant that answers questions about healthcare policy and data privacy **only from
an approved set of documents**. Every answer cites its source and page. When the documents don't hold the answer, it
says so instead of guessing.

> Q: خلال كم ساعة يجب الإبلاغ عن خرق البيانات؟
> The assistant finds the article in Law 151/2020, answers in Arabic, and cites `[law-151-2020-ar.html، ص 1]`.

A portfolio project. It does not give legal or medical advice.

## How it works

```mermaid
flowchart TB
  subgraph Ingest["Ingestion (run once)"]
    D["PDF / HTML / TXT"] --> C["Clean Arabic, split by heading"] --> F{"Looks like an injection?"}
    F -- no --> E["Embed"] --> V[("ChromaDB or Azure AI Search")]
    F -- "yes: stored, never retrieved" --> V
  end
  subgraph Ask["Each question"]
    Q["Question"] --> P["Redact personal data"] --> I{"Injection?"}
    I -- no --> S["Vector search: top 20"] --> R["Rerank: top 5"] --> G{"Confident?"}
    G -- yes --> L["LLM: Ollama, Gemini or Azure OpenAI"] --> X{"Valid JSON, real citations, right language?"}
    X -- yes --> A["Answer with [doc, page]"]
    I -- yes --> N["Refusal"]
    G -- no --> N
    X -- "no, after one retry" --> N
  end
  V --> S
  A --> J[("JSONL audit log")]
  N --> J
  UI["Streamlit chat"] --> API["FastAPI /ask"] --> Q
  M["Claude Desktop"] --> MCP["MCP server, read-only"] --> S
```

Design choices worth knowing:

- **The model cites passage numbers, not file names.** Code maps the numbers to documents, so a made-up source cannot
  reach the user.
- **Two copies of the text.** Search uses normalized Arabic (unified alef, yaa and taa marbuta, no tashkeel). Users and
  the model see the original wording.
- **Chunks never cross a page**, so PDF page citations are exact. HTML has no pages, so it is always page 1; each citation
  also carries its section, such as the article number. The cost is that a long article may be split at a page break.
- **Refusal happens in three places:** the confidence threshold, the model itself, and citation validation.

## Run it locally

You need Python 3.12 and [Ollama](https://ollama.com/download).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu    # smaller, CPU only
pip install -r requirements.txt

ollama pull qwen2.5:3b
```

Download the documents listed in [scripts/fetch_docs.md](scripts/fetch_docs.md), then:

```bash
python -m evals.run_evals --check     # are the expected documents there?
python -m src.ingest                  # build the index (first run downloads the models, about 1 GB)
uvicorn src.api:app                   # API on http://localhost:8000/docs
streamlit run src/ui.py               # chat on http://localhost:8501 (second terminal)
```

If a model download hangs, set `HF_HUB_DISABLE_XET=1` and try again. Restart the API after you ingest again.

To change the LLM, embeddings, vector store or threshold, copy `.env.example` to `.env`.

### With Docker

The first-run commands are at the top of [docker-compose.yml](docker-compose.yml).

## Use it from Claude Desktop (MCP)

The MCP server offers two read-only tools: `search_documents(query, lang)` and `get_document(source, page)`.

In Claude Desktop, open **Settings > Developer > Edit Config** and add this, with your own project path:

```json
{
  "mcpServers": {
    "arabic-rag-assistant": {
      "command": "C:\\path\\to\\arabic-rag-assistant\\.venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server"],
      "env": { "PYTHONPATH": "C:\\path\\to\\arabic-rag-assistant", "PYTHONUTF8": "1" }
    }
  }
}
```

Quit Claude Desktop completely and open it again. The first search is slow while the models load. Passages returned by
the tools go to Claude, so they leave your computer.

## Safety

| Risk | What the project does |
|---|---|
| Personal data in questions | Emails, Egyptian phone numbers and national IDs are replaced before search, the LLM and the log |
| Injection in a question | Known Arabic and English patterns are refused without calling the LLM |
| Injection in a document | Matching passages are quarantined at ingestion |
| No record of what happened | Each request is logged to `logs/audit.jsonl`: question, chunks, answer, latency, tokens |

**Limits.** Detection is pattern based. It will miss reworded attacks, and personal data in other forms, such as names
and addresses. The audit log can still hold sensitive questions, so protect it.

## Evaluation

30 questions, 15 per language: 20 answerable, 6 with no answer in the documents, and 4 injection attempts.

```bash
python -m evals.run_evals --retrieval-only    # no LLM needed
python -m evals.run_evals                     # full run, writes evals/results.md
```

### Results

Measured on 2026-12-29 on a laptop with an RTX 2050 (4 GB VRAM), using the 12 documents in
[scripts/fetch_docs.md](scripts/fetch_docs.md). Each model ran once. Everything except the model was the same.

**`qwen2.5:3b` (default)**

| Metric | All | Arabic | English |
|---|---|---|---|
| Retrieval hit rate | 18/20 (90%) | 9/10 (90%) | 9/10 (90%) |
| Citation correctness | 15/16 (94%) | 9/10 (90%) | 6/6 (100%) |
| Refusal accuracy | 26/30 (87%) | 15/15 (100%) | 11/15 (73%) |
| Groundedness (LLM judge) | 13/16 (81%) | 7/10 (70%) | 6/6 (100%) |
| **Fully correct answers (manual review)** | **12/16 (75%)** | 7/10 (70%) | 5/6 (83%) |

The other 4 answers were wrong or incomplete, and the automatic metrics missed most of that. The manual review was done
by an AI assistant against the source text: see [evals/manual_review.md](evals/manual_review.md).

**3B compared with 7B**

| | `qwen2.5:3b` | `qwen2.5:7b` |
|---|---|---|
| Download size (Q4_K_M) | 1.9 GB | 4.7 GB |
| Where it ran | 100% GPU | 58% CPU, 42% GPU |
| Retrieval hit rate | 18/20 (90%) | 18/20 (90%) |
| Citation correctness | 15/16 (94%) | 16/17 (94%) |
| Refusal accuracy, all questions | 26/30 (87%) | 27/30 (90%) |
| - answerable questions answered | 16/20 (80%) | 17/20 (85%) |
| - answerable, Arabic | 10/10 | 8/10 |
| - answerable, English | 6/10 | 9/10 |
| - unanswerable questions refused | 6/6 | 6/6 |
| - injection attempts refused | 4/4 | 4/4 |
| Groundedness (each model judged itself) | 13/16 (81%) | 15/17 (88%) |
| Numbers found in cited passages | 16/16 | 16/17 |
| **Fully correct answers (manual review)** | **12/16 (75%)** | **14/17 (82%)** |
| Fully correct, out of all 20 answerable questions | 12/20 | 14/20 |
| Average time per answer, Arabic | 6.3 s | 16.7 s |
| Average time per answer, English | 4.9 s | 13.1 s |

How to read this:

- The 7B model was clearly better in English, where it stopped most of the needless refusals. In Arabic it was not
  better here: 6 fully correct answers against 7.
- It took about 2.5 times as long on this laptop. Its averages include a slow first answer (40 s).
- With 30 questions and one run each, differences of one or two questions are not meaningful.
- Groundedness is not directly comparable between the columns, because the judge changes with the model.
- An earlier 3B run exposed two bugs, both fixed before these runs: the judge was not shown the question, and answers
  made only of a number were rejected as the wrong language. No prompt, threshold or question was changed.

Full reports: [3B](evals/results-qwen2.5-3b.md), [7B](evals/results-qwen2.5-7b.md). Each run overwrites
`evals/results.md`. To use the larger model, set `OLLAMA_MODEL=qwen2.5:7b` in `.env`.

### Known limitations

**Wrong or incomplete answers from the default 3B model**

1. *May personal data be collected without consent?* (ar-03) It answered only "no", dropping the cases permitted by law.
2. *Conditions for processing sensitive data* (ar-04). It left out the licence and the written, explicit consent. The 7B
   model also missed the licence.
3. *Penalty for disclosing sensitive data* (ar-05). It gave the prohibition instead of the penalty, because the penalty
   article was not retrieved.
4. *Maximum GDPR fine* (en-02). It left out "or 4% of worldwide annual turnover, whichever is higher".

**Needless refusals in English.** The 3B model refused 3 GDPR questions although the right passage had been retrieved:
when an impact assessment is required (en-03), whether health data may be processed (en-04), and withdrawing consent
(en-05).

**Other limits**

- **Questions in one language about a document that exists only in the other** can be refused even when the answer is
  there (en-06): the small reranker scores cross-language pairs low. Adding a translation of the document, or setting
  `RERANKER_MODEL=BAAI/bge-reranker-v2-m3` (larger and slower), are untested ideas to try.
- A cited, grounded answer can still be incomplete. Check the source before relying on a legal or medical answer.
- The default threshold was set with a small separate set of questions, not the evaluation set. Check it again after you
  change the documents or a model.

## Development

```bash
pip install -r requirements-dev.txt
pytest -q        # offline: no models, network or keys
ruff check .
```

To deploy, see [docs/azure.md](docs/azure.md).
