# esorag

> A stab at an esoteric library to help in the journey of an initiate on the path.

**esorag** is a personal, fully-local RAG (Retrieval-Augmented Generation) system — my own LLM
assistant for asking questions about the esoteric traditions: resonance, hermetics, the OBE /
astral projection work, and beyond. Instead of a general-purpose model that hedges and
hallucinates, the goal is an assistant grounded in *my* library — the texts I actually study —
that answers from the source and cites where it found the answer.

This is my first RAG. It's a learning project as much as a tool, so the design is deliberately
simple and will evolve as I go. **Everything runs on my own machine** — the books, the search
index, and the model. Nothing gets uploaded anywhere.

---

## Why

General LLMs are broad but shallow on esoteric material, and they hallucinate confidently on
exactly the topics where precision matters. RAG fixes this by grounding answers in a curated
corpus:

1. **Ingest** the source texts (books, PDFs, notes, transcripts) into a searchable form.
2. **Retrieve** the passages most relevant to a question.
3. **Generate** an answer from *those passages*, with citations back to the source.

The result is an assistant that speaks from the tradition, points you to the primary text, and
says "I don't know" when the library doesn't cover it.

---

## Architecture

```
  documents/                  question
   (PDFs, EPUB,                   │
    txt, md)                      ▼
      │                    ┌─────────────┐
      ▼                    │  embed the  │
 ┌──────────┐              │  question   │  (local model)
 │  ingest  │              └──────┬──────┘
 │  + chunk │                     │
 └────┬─────┘                     ▼
      │                    ┌─────────────┐
      ▼                    │  retrieve   │
 ┌──────────┐   vectors    │  top-k      │
 │  embed   ├────────────► │  passages   │
 └──────────┘  (local)     └──────┬──────┘
      │                           │
      ▼                           ▼
 ┌──────────────┐          ┌─────────────┐
 │ vector store │◄─────────┤   prompt    │
 │  (Chroma,    │          │  + context  │
 │   on disk)   │          └──────┬──────┘
 └──────────────┘                 ▼
                            ┌─────────────┐
                            │  local LLM   │
                            │  (Ollama)    │
                            │  answer +    │
                            │  citations   │
                            └─────────────┘
```

**Pipeline stages:**

- **Ingestion** — load documents, split them into overlapping chunks that preserve context.
- **Embedding** — turn each chunk into a vector with a local embedding model.
- **Indexing** — store vectors in an on-disk vector database for fast similarity search.
- **Retrieval** — embed the question, pull the most similar chunks.
- **Generation** — feed the question + retrieved chunks to a local LLM, asking it to answer
  *only* from the provided context and cite its sources.

---

## Tech stack

Chosen to keep the learning curve gentle for a first RAG while staying 100% local.

| Concern         | Choice                          | Why                                                        |
| --------------- | ------------------------------- | ---------------------------------------------------------- |
| Language        | Python 3.11+                    | The RAG ecosystem lives here.                              |
| Orchestration   | [LlamaIndex]                    | Loaders, chunking, retrieval, query engine out of the box. |
| Embeddings      | sentence-transformers (local)   | e.g. `BAAI/bge-small-en-v1.5` — runs on CPU, no API.       |
| Vector store    | [Chroma]                        | Simple, persistent, on-disk — no server to run.            |
| LLM             | [Ollama]                        | Local models (Llama 3.1, Mistral, etc.). No data leaves.   |
| Interface       | CLI                             | Fastest to build and iterate on. A UI can come later.      |

> **Note on local quality:** a local model won't match a frontier model at raw reasoning.
> That's an accepted tradeoff for privacy. Because RAG puts the *source text* in front of the
> model, the local LLM mostly has to summarize and quote — a job small models do well. The LLM
> sits behind a port (see [Project structure](#project-structure)), so trying a different
> Ollama model is a config change, not a rewrite.

[LlamaIndex]: https://docs.llamaindex.ai/
[Chroma]: https://www.trychroma.com/
[Ollama]: https://ollama.com/

---

## Project structure

The code follows an **onion / layered architecture** (a natural fit coming from Django): the
domain core has no idea LlamaIndex, Chroma, or Ollama exist. Every external concern — embedding
model, vector store, document loaders, the LLM — lives behind a **port** (an abstract
interface) with a concrete **adapter** in the infrastructure layer. Dependencies point inward
only, so any of those tools can be swapped without touching the core, and the core is testable
with fakes.

```
esorag/
├── domain/          # pure core: entities & value objects
│   │                #   (LoadedDocument, Passage, Answer, Citation)
│   └── ports/       # abstract interfaces the core depends on
│                    #   (DocumentLoader, KnowledgeBase, LanguageModel)
├── application/     # use cases / orchestration — the "services" layer
│   │                #   IngestLibrary, AskQuestion — depend on ports, not adapters
│   └── prompts.py   #   grounded-prompt construction
├── infrastructure/  # adapters: concrete implementations of the ports
│   ├── loaders/     #   LlamaIndex file loader (pdf / epub / txt / md)
│   ├── vectorstore/ #   Chroma + local embeddings behind the KnowledgeBase port
│   └── llm/         #   Ollama adapter
├── interface/       # entry points
│   └── cli/         #   the `esorag` command (Typer)
└── config.py        # composition root: build adapters, inject into use cases
```

> **Why only three ports, not five?** Embedding model and vector store aren't
> separate ports — they're implementation details *inside* the Chroma-backed
> `KnowledgeBase` adapter, because the core never needs to talk to them directly.
> The RAG flow that *does* matter — retrieve → build grounded prompt → generate —
> lives explicitly in the `AskQuestion` use case, in plain Python.

**The rule:** `domain` and `application` import nothing from `infrastructure`. Wiring happens
at the edge (`config.py` / the CLI), which constructs adapters and injects them into use cases
— dependency inversion, the same instinct as swapping a Django backend behind a settings flag.

Code style: **PEP 8**, type hints throughout, small focused modules.

---

## Building your library — the hard part

The answers are only as good as the corpus. This is the biggest open question in the project:
**where the texts come from and how to get them into clean, correctly-formatted input.**

### Where the texts live

Source texts live in a local `documents/` directory (gitignored — the books are not
redistributed here). The system indexes whatever you put there.

### Supported formats (planned)

LlamaIndex can load several formats, but *quality varies enormously*:

| Format        | Notes                                                                        |
| ------------- | ---------------------------------------------------------------------------- |
| `.txt` / `.md`| **Best.** Clean text in, clean chunks out. Convert to these when you can.     |
| `.epub`       | Good — structured text, converts cleanly.                                     |
| `.pdf` (text) | OK — extraction can mangle columns, headers/footers, footnotes.              |
| `.pdf` (scan) | **Hardest.** Image-only scans need OCR before they're usable (see below).    |

### The data-prep problem (notes to self)

- **Scanned books need OCR.** Image PDFs contain no text. Run them through OCR
  (e.g. [`ocrmypdf`], or Tesseract) *before* ingestion, then spot-check the output — esoteric
  texts use archaic spellings, diagrams, and symbols that OCR mangles.
- **Clean before chunking.** Strip page numbers, running headers/footers, and hyphenation
  artifacts (`resonan-\nce` → `resonance`). Garbage in the chunks becomes garbage in the
  retrieval.
- **Preserve structure where possible.** Chapter and section boundaries make far better chunk
  edges than a blind character count. Markdown headings help the chunker respect them.
- **Keep citation metadata.** Store title / author / chapter / page with each chunk so answers
  can point back to the real source — the whole point of grounding.
- **Mind the copyright.** Keep the library personal; don't redistribute texts you don't have
  the right to share.

### Sourcing ideas

- Public-domain esoteric classics (many hermetic and occult works are old enough): Project
  Gutenberg, Internet Archive, sacred-texts.com.
- Personal ebooks you own (convert with [Calibre] to `.txt`/`.md`/`.epub`).
- Your own notes, journals, and practice logs — arguably the highest-signal source.
- Transcripts of lectures/talks (auto-transcribe audio, then clean).

[`ocrmypdf`]: https://ocrmypdf.readthedocs.io/
[Calibre]: https://calibre-ebook.com/

---

## Getting started

**Prerequisites:** Python 3.11+, and [Ollama] installed with the model pulled.

```bash
# clone
git clone git@github.com:sdobbelaere/esorag.git
cd esorag

# set up a virtual environment
python3.13 -m venv venv
source venv/bin/activate

# install esorag and its dependencies (pyproject.toml is the source of truth)
pip install -e ".[dev]"

# ...or reproduce the exact pinned versions instead:
#   pip install -r requirements.txt && pip install -e . --no-deps

# install + start Ollama, then pull the default local model (~2 GB)
brew install ollama
brew services start ollama
ollama pull llama3.2:3b
```

Usage:

```bash
# 1. try it on the bundled public-domain sample (The Kybalion)
esorag ingest sample_documents
esorag ask "What does the hermetic principle of vibration say?"

# 2. or point it at your own library
esorag ingest ./documents
esorag ask "What does the hermetic principle of vibration say about resonance?"
```

`ingest` chunks, embeds, and stores your texts in an on-disk Chroma index under `.esorag/`.
`ask` retrieves the most relevant passages, hands them to the local model, and prints an answer
with its sources. The first `ingest` downloads the embedding model (~130 MB) once.

---

## Topics this is built to cover

- Hermetics & the Hermetic principles
- Resonance & vibration
- Out-of-body experience (OBE) / astral projection
- Esoteric practice and the initiate's path more broadly

---

## Testing

Two layers, because an LLM app has two very different things to test:

```bash
pytest            # fast, deterministic unit tests (no model, milliseconds)
pytest -m eval    # opt-in evals against the real local model
```

- **Unit tests** (`tests/`) exercise the RAG *logic* — refusal on empty retrieval,
  citation dedup, prompt assembly, ingest counts — using in-memory fakes for the ports
  (`tests/fakes.py`). They need no model, vector store, or network, so they run in
  milliseconds. This is the safety net.
- **Evals** (`tests/evals/`) run the *real* pipeline and assert *properties* of the
  output (the answer mentions what the source says; it refuses when the corpus doesn't
  cover the question) rather than exact text, since model output is non-deterministic.
  They index the bundled sample, and **skip automatically** if Ollama isn't running.

## Roadmap

- [x] Onion scaffold: domain / application / infrastructure / interface
- [x] Document ingestion + chunking (with citation metadata)
- [x] Local embedding + on-disk Chroma index
- [x] Retrieval over the index
- [x] CLI (`esorag ingest` / `esorag ask`)
- [ ] Answer generation with citations (Ollama) — code done, pending a pulled model
- [x] Unit tests for the use cases (fakes for the ports, no model needed)
- [x] Evals — quality checks on real model output (grounding, refusal)
- [ ] Corpus: source + OCR + clean a first real batch of texts
- [ ] (stretch) Conversational memory across a session
- [ ] (stretch) Try different local models behind the LLM port
- [ ] (stretch) Simple local web UI

---

## Status

🌱 **Walking skeleton.** The full onion structure is in place and the retrieval half of the
pipeline is proven end-to-end (ingest → chunk → embed → Chroma → retrieve, verified against the
bundled Kybalion sample). Generation is wired but needs a local Ollama model pulled to light up
`ask`. Next: a real corpus and tests.

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
