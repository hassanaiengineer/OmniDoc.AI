"""
OmniDoc AI - Enterprise OCR Document Intelligence Platform
Developed by Hassan Khan
Email: hassanaiengineer@gmail.com
Phone: +923131569393
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from app.routers import documents, ocr, cleaning, rag, settings

app = FastAPI(
    title="OmniDoc AI",
    description="Enterprise OCR-first document intelligence platform with Gemini 2.0 Flash + RAG",
    version="1.0.0",
    contact={
        "name": "Hassan Khan",
        "email": "hassanaiengineer@gmail.com",
    }
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create directories if they don't exist
os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Mount static files
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# Include routers
app.include_router(documents.router, prefix="/api/documents", tags=["Documents"])
app.include_router(ocr.router, prefix="/api/ocr", tags=["OCR"])
app.include_router(cleaning.router, prefix="/api/cleaning", tags=["Text Cleaning"])
app.include_router(rag.router, prefix="/api/rag", tags=["RAG"])
app.include_router(settings.router, prefix="/api/settings", tags=["Settings"])

@app.get("/")
async def root():
    return {
        "name": "OmniDoc AI",
        "version": "1.0.0",
        "description": "Enterprise OCR Document Intelligence Platform",
        "developer": "Hassan Khan",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
