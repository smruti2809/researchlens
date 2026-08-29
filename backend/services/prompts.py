"""
[Anushka] Prompt templates — STUB.

Central place for RAG answer prompts and the gap-statement phrasing prompt.
"""

RAG_ANSWER_PROMPT = """TODO(Anushka): write the grounded-answer prompt template.
Should take retrieved chunk text + the user's question and produce a cited answer.
"""

GAP_STATEMENT_PROMPT = """TODO(Anushka): write the prompt that turns a flagged
(method, dataset, paper_count) table into a one-sentence "potential research
opportunity" statement. The LLM should only phrase the finding, not invent it.
"""
