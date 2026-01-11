"""
Pydantic models for OmniDoc AI
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class CleaningMode(str, Enum):
    SIMPLE = "simple"
    ADVANCED = "advanced"


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentBase(BaseModel):
    filename: str
    file_size: int
    page_count: int = 0
    status: DocumentStatus = DocumentStatus.PENDING


class DocumentCreate(DocumentBase):
    pass


class DocumentResponse(DocumentBase):
    id: str
    created_at: datetime
    updated_at: datetime
    extracted_text: Optional[str] = None
    cleaned_text: Optional[str] = None
    confidence_score: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True


class DocumentListResponse(BaseModel):
    documents: List[DocumentResponse]
    total: int


class OCRRequest(BaseModel):
    document_id: str


class OCRResponse(BaseModel):
    document_id: str
    extracted_text: str
    page_count: int
    confidence_score: float
    processing_time: float
    metadata: Dict[str, Any]


class CleaningRequest(BaseModel):
    document_id: str
    mode: CleaningMode = CleaningMode.SIMPLE
    gemini_api_key: Optional[str] = None
    preserve_structure: bool = True
    output_format: str = "txt"  # txt, markdown, json


class CleaningResponse(BaseModel):
    document_id: str
    original_text: str
    cleaned_text: str
    mode: CleaningMode
    improvements: List[str]
    download_url: str


class RAGRequest(BaseModel):
    query: str
    document_ids: List[str]
    gemini_api_key: str
    temperature: float = Field(default=0.3, ge=0, le=1)
    max_tokens: int = Field(default=2048, ge=100, le=8192)
    top_k: int = Field(default=5, ge=1, le=20)


class RAGResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    document_references: List[str]


class RAGIndexRequest(BaseModel):
    document_ids: List[str]


class RAGIndexResponse(BaseModel):
    indexed_documents: int
    total_chunks: int
    status: str


class SettingsRequest(BaseModel):
    gemini_api_key: Optional[str] = None
    default_language: str = "eng"
    auto_clean: bool = False
    preserve_layout: bool = True
    output_format: str = "txt"


class SettingsResponse(BaseModel):
    settings: Dict[str, Any]
    updated: bool


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    code: Optional[str] = None


class DownloadRequest(BaseModel):
    document_id: str
    format: str = "txt"  # txt, markdown, json, pdf


class BatchOCRRequest(BaseModel):
    document_ids: List[str]


class BatchOCRResponse(BaseModel):
    results: List[OCRResponse]
    total_processed: int
    failed: int


class TextPreviewResponse(BaseModel):
    document_id: str
    preview: str
    total_characters: int
    total_words: int
    total_pages: int
