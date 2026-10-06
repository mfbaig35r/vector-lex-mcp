"""Context building for RAG — format retrieved chunks for the LLM."""

from __future__ import annotations


def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks as XML-tagged documents for RAG context.

    XML structure gives the LLM clean index handles for citation ([Source N])
    and separates metadata from content for better grounding.
    """
    blocks = []
    for i, chunk in enumerate(chunks, 1):
        meta_parts = []
        if chunk.get("document_type"):
            meta_parts.append(f"type: {chunk['document_type']}")
        if chunk.get("filing_party"):
            meta_parts.append(f"party: {chunk['filing_party']}")
        if chunk.get("filing_date"):
            meta_parts.append(f"date: {chunk['filing_date']}")
        if chunk.get("section_heading"):
            meta_parts.append(f"section: {chunk['section_heading']}")
        if chunk.get("page_start") is not None:
            page = chunk["page_start"]
            if chunk.get("page_end") and chunk["page_end"] != page:
                page = f"{page}-{chunk['page_end']}"
            meta_parts.append(f"pages: {page}")
        if chunk.get("topic"):
            meta_parts.append(f"topic: {chunk['topic']}")

        source = chunk.get("source_filename", "unknown")
        meta_str = " | ".join(meta_parts)

        blocks.append(
            f'<document index="{i}">\n'
            f"<source>{source}</source>\n"
            f"<meta>{meta_str}</meta>\n"
            f"<content>\n{chunk['text']}\n</content>\n"
            f"</document>"
        )

    return "<documents>\n" + "\n\n".join(blocks) + "\n</documents>"


def build_sources(chunks: list[dict]) -> list[dict]:
    """Build compact source list for the SSE sources event."""
    sources = []
    for i, chunk in enumerate(chunks, 1):
        sources.append(
            {
                "index": i,
                "source_filename": chunk.get("source_filename", ""),
                "document_type": chunk.get("document_type", ""),
                "filing_party": chunk.get("filing_party", ""),
                "filing_date": chunk.get("filing_date"),
                "topic": chunk.get("topic"),
                "relevance": chunk.get("relevance"),
                "section_heading": chunk.get("section_heading"),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "text_preview": chunk["text"][:200],
            }
        )
    return sources
