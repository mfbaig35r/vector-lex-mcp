from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"
    max_tokens: int = 16384

    # Supabase PostgreSQL
    database_url: str = ""

    # Supabase S3 Storage
    s3_endpoint: str = ""
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""
    s3_bucket: str = "file-uploads"
    s3_region: str = "us-east-1"

    # Processing auth
    processor_secret: str = ""

    # Chunking
    chunk_target_tokens: int = 500
    chunk_overlap_chars: int = 200
    max_chunk_tokens: int = 1000

    # Validation thresholds
    structuring_coverage_threshold: float = 0.95
    chunking_coverage_threshold: float = 0.98

    # Enrichment
    enrich_chunks: bool = True

    # Pipeline — large document handling
    large_doc_char_threshold: int = 80_000
    llm_page_window_size: int = 15
    llm_page_window_overlap: int = 2

    model_config = {"env_prefix": "", "env_file": ".env"}


settings = Settings()
