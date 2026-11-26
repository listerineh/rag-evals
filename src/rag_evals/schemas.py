from pydantic import BaseModel, Field

from rag_evals.retrieval import DEFAULT_MODE, Mode


class DocumentIn(BaseModel):
    external_id: str = Field(min_length=1, max_length=200)
    title: str = ""
    text: str = Field(min_length=1)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=500)


class IngestResponse(BaseModel):
    documents: int
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: Mode = DEFAULT_MODE


class SourceOut(BaseModel):
    source: str
    document_id: str
    title: str
    text: str


class CitationOut(BaseModel):
    source: str
    document_id: str
    cited_text: str


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    cost_usd: float


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    sources: list[SourceOut]
    model: str
    refused: bool
    usage: UsageOut
    retrieval_ms: float
    generation_ms: float


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=100)
    mode: Mode = DEFAULT_MODE


class SearchHitOut(BaseModel):
    source: str
    document_id: str
    score: float
    text: str
