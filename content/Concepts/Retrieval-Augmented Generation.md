---
type: concept
aliases: [RAG, Retrieval-Augmented Generation]
course: [IR, AGAI]
tags: [neural-ir]
status: complete
---

# Retrieval-Augmented Generation

> [!definition] Retrieval-Augmented Generation (RAG)
> **RAG** is a framework that combines a retrieval model (which finds relevant documents) with a generative model (like an LLM). Instead of relying solely on its internal knowledge, the generator "reads" the retrieved documents to provide more accurate, grounded, and up-to-date answers.

> [!formula] The RAG Pipeline
> 1. **Retrieve**: Given a query $q$, find the top-$k$ relevant documents $D = \{d_1, ..., d_k\}$ from a knowledge base.
> 2. **Augment**: Create an expanded prompt: `Context: [D] Question: [q]`.
> 3. **Generate**: The LLM produces an answer $a$ conditioned on the context: $P(a | q, D)$.

> [!intuition] Open Book Exam
> Traditional LLMs (like GPT-4) are like a student taking an exam from memory. They might get facts wrong (hallucinate). RAG turns the exam into an "open book" test. The system searches the library, finds the right page, and then writes an answer based on what it's looking at.

## Why Use RAG?

- **Factuality**: Can reduce hallucinations by grounding the answer in retrieved text, which the answer can cite (attribution).
- **Freshness**: You don't need to retrain the model to update its knowledge; you just update the documents in the retriever's index.
- **Transparency**: Users can see the source documents used to generate the answer.
- **Privacy**: Allows LLMs to answer questions about private data without that data ever being part of the model's training set.

## Limits

- **No guarantee of correctness:** the retriever can miss the right passage, and the generator can ignore or misread what it gets (passages in the middle of a long context are used poorly; similar but non-answering passages, distractors, hurt).
- **Extra machinery:** a retriever and a datastore are needed; the model does not search its own weights.
- **Single-step retrieval fails on multi-hop questions:** one query on the whole question rarely returns all the facts needed (see [[Agentic Search]]).

## Connections

- **Retriever part**: Can use [[BM25]], [[BERT for IR]] (Dense Retrieval), or [[uniCOIL]].
- **Generator part**: Large Language Models (LLMs).
- **Problem solved**: Hallucination, outdated information in weights.

## Appears In

- [[IR-L09 - RAG]]
- [[AGAI-L08 - Tools, Memory and Planning]]
- [[AGAI-L09 - Agentic Retrieval]]
