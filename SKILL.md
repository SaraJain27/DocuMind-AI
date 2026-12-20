
---
name: documind-ai
description: Analyze PDFs and text-containing images using OCR, semantic search, and Retrieval-Augmented Generation. Extract information, answer document questions, provide supporting evidence, and abstain when the uploaded documents do not contain sufficient information.
---

# DocuMind AI – Document Intelligence Skill

## Overview

DocuMind AI is an intelligent document analysis skill that helps users understand information stored in PDF files and images.

It uses Optical Character Recognition (OCR), semantic search, vector embeddings, and Retrieval-Augmented Generation (RAG) to answer natural-language questions using document evidence.

## Core Capabilities

1. **Document Processing**
   - Accept PDF files and images containing readable text.
   - Extract PDF text using PyMuPDF.
   - Extract image text using PaddleOCR.

2. **Semantic Search**
   - Split extracted content into smaller chunks.
   - Generate embeddings using Sentence Transformers.
   - Use FAISS for efficient similarity-based retrieval.

3. **Document Question Answering**
   - Understand natural-language questions.
   - Retrieve relevant document passages.
   - Generate context-grounded answers using an OpenAI language model.

4. **Evidence-Based Responses**
   - Provide supporting document excerpts.
   - Use retrieved evidence to support answers.
   - Avoid unsupported assumptions.
   - Clearly state when the available documents do not contain sufficient information.

5. **Document Identification**
   - Generate document identifiers.
   - Associate retrieved information with the uploaded document.

## Technology Stack

- Python
- PaddleOCR
- PyMuPDF
- Sentence Transformers
- FAISS
- LangChain
- OpenAI GPT-4o-mini
- Streamlit

## Instructions for the AI Agent

When a user asks you to analyze a document:

### Step 1: Identify the Input

Determine whether the user has provided a PDF or an image.

If no document is available, ask the user to upload one.

### Step 2: Extract Document Content

Use the project's existing ingestion module.

- Extract text from PDFs using PyMuPDF.
- Extract text from images using PaddleOCR.
- Handle extraction errors clearly.

### Step 3: Prepare Document Data

Use the existing chunking module to divide extracted text into manageable passages.

Generate embeddings using the configured Sentence Transformers model.

### Step 4: Retrieve Relevant Information

Use the existing FAISS semantic search implementation to retrieve passages relevant to the user's question.

Do not invent document content.

### Step 5: Generate Answers

Use the existing RAG pipeline and configured OpenAI language model.

Answer using the retrieved document context only.

### Step 6: Verify Evidence

- Include relevant supporting excerpts when available.
- Do not fabricate page references or citations.
- If evidence is insufficient, clearly say that the answer cannot be found in the provided document.
- Preserve important numerical values, dates, names, and terminology.

### Step 7: Present Results

Provide clear, structured and concise answers.

Use tables when comparing extracted information.

## Project Integration

This skill is designed to work with the existing DocuMind-AI repository.

Expected project modules:

- `app.py` – Streamlit application.
- `ingestion/document_loader.py` – Document ingestion and text extraction.
- `retrieval/chunking.py` – Document chunking.
- `retrieval/semantic_search.py` – Semantic retrieval.
- `retrieval/rag.py` – RAG-based answer generation.
- `evaluation/` – Evaluation and reliability testing.
- `rebuild_indexes.py` – Index rebuilding.

Before executing any operation, inspect the available project files and reuse the existing implementations.

Do not assume that a function exists without checking its implementation.

## Environment Requirements

- Python 3.10
- Install dependencies using `requirements.txt`.
- Configure an OpenAI API key through the environment.

Required environment variable:

`OPENAI_API_KEY`

Never expose, print, commit, or share API keys.

Never include private credentials in the skill package.

## Error Handling

- If a document cannot be read, explain the problem.
- If OCR fails, report the extraction issue.
- If retrieval returns no useful passages, do not generate an unsupported answer.
- If the OpenAI API is unavailable, explain that answer generation could not be completed.
- Never claim that document processing succeeded unless it actually did.

## Limitations

- OCR quality depends on image clarity and document quality.
- Answers depend on the accuracy of extracted text and retrieved passages.
- An OpenAI API key is required for the configured LLM functionality.
- Very large documents may require additional processing time.
- Evaluation results do not guarantee perfect accuracy on every document.

## Example User Requests

- Summarize this PDF.
- What is the total amount mentioned in this document?
- Find the payment terms.
- Extract important dates and deadlines.
- What does this document say about refund policies?
- Compare two uploaded documents.
- Find the paragraph supporting this answer.

## Important Rules

1. Always prioritize document evidence.
2. Never fabricate information.
3. Never invent citations or page numbers.
4. Clearly communicate uncertainty.
5. Protect user documents and API credentials.
6. Reuse the existing project implementation wherever possible.
