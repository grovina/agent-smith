# Agent Smith 🕴

A tiny Python agent that can call tools and use a RAG index.

## Quickstart

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Create `.env` from `.env.example` and add your keys.

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the console chat:

   ```bash
   python main.py
   ```

## Structure

```mermaid
flowchart TD
  main[main] --> agent[agent]
  agent --> core{core}
  agent --> tools{tools}
  core --> llm[LLM]
  core --> embed[Embedder]
  core --> conf[Config]
  tools --> rag[Rag]
  tools --> wiki[Wiki]
```
