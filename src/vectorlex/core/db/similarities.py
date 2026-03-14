"""Pre-compute IDF-weighted Jaccard similarity between documents."""

from __future__ import annotations

import logging

from .connection import db_transaction

logger = logging.getLogger(__name__)

# IDF-weighted Jaccard over key_concepts from medium/high relevance chunks.
# Filters out low-relevance chunks (boilerplate headers, captions) so that
# similarity reflects substantive legal concepts rather than shared formatting.
#
# Only pairs with similarity > 0.01 are stored — the UI filters client-side.
_RECOMPUTE_SQL = """
WITH doc_concepts AS (
  SELECT DISTINCT document_id, unnest(key_concepts) AS concept
  FROM document_chunks
  WHERE user_id = %(user_id)s
    AND relevance IN ('medium', 'high')
    AND key_concepts IS NOT NULL
),
concept_weights AS (
  SELECT concept, 1.0 / COUNT(DISTINCT document_id) AS idf
  FROM doc_concepts
  GROUP BY concept
),
doc_weighted AS (
  SELECT dc.document_id, SUM(cw.idf) AS total_weight
  FROM doc_concepts dc
  JOIN concept_weights cw ON dc.concept = cw.concept
  GROUP BY dc.document_id
),
shared AS (
  SELECT a.document_id AS doc_a, b.document_id AS doc_b,
         SUM(cw.idf) AS intersection_weight,
         array_agg(DISTINCT a.concept ORDER BY a.concept) AS shared_concepts
  FROM doc_concepts a
  JOIN doc_concepts b ON a.concept = b.concept AND a.document_id < b.document_id
  JOIN concept_weights cw ON a.concept = cw.concept
  GROUP BY a.document_id, b.document_id
)
INSERT INTO document_similarities (user_id, doc_a, doc_b, similarity, shared_concepts)
SELECT %(user_id)s, s.doc_a, s.doc_b,
       s.intersection_weight / (da.total_weight + db.total_weight - s.intersection_weight),
       s.shared_concepts
FROM shared s
JOIN doc_weighted da ON s.doc_a = da.document_id
JOIN doc_weighted db ON s.doc_b = db.document_id
WHERE s.intersection_weight / (da.total_weight + db.total_weight - s.intersection_weight) > 0.01
"""


def get_similarities_for_document(document_id: str) -> list[dict]:
    """Get all similarity pairs where doc_a or doc_b matches, joined with doc titles."""
    from .connection import db_cursor

    with db_cursor() as cur:
        cur.execute(
            """
            SELECT s.id, s.doc_a, s.doc_b, s.similarity, s.shared_concepts,
                   da.document_title AS title_a, da.source_filename AS filename_a,
                   db.document_title AS title_b, db.source_filename AS filename_b
            FROM document_similarities s
            JOIN documents da ON s.doc_a = da.id
            JOIN documents db ON s.doc_b = db.id
            WHERE s.doc_a = %s OR s.doc_b = %s
            ORDER BY s.similarity DESC
            """,
            [document_id, document_id],
        )
        rows = cur.fetchall()
        return [
            {
                "id": str(r[0]),
                "doc_a": str(r[1]),
                "doc_b": str(r[2]),
                "similarity": float(r[3]),
                "shared_concepts": r[4] if r[4] else [],
                "title_a": r[5],
                "filename_a": r[6],
                "title_b": r[7],
                "filename_b": r[8],
            }
            for r in rows
        ]


def recompute_similarities(user_id: str) -> int:
    """Delete and recompute document similarities for a user.

    Must recompute the entire user because IDF weights shift when documents
    are added or removed (a concept that was unique is no longer unique).

    Returns the number of similarity pairs stored.
    """
    with db_transaction() as cur:
        cur.execute(
            "DELETE FROM document_similarities WHERE user_id = %(user_id)s",
            {"user_id": user_id},
        )
        cur.execute(_RECOMPUTE_SQL, {"user_id": user_id})
        count = cur.rowcount
        logger.info(f"Stored {count} similarity pairs for user {user_id}")
        return count
