"""
Documents Router for OmniDoc AI
Handles document upload, listing, and management
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse
from typing import List, Optional
import os

from app.services import document_store, ocr_service
from app.models.schemas import (
    DocumentResponse, 
    DocumentListResponse,
    TextPreviewResponse,
    ErrorResponse
)

router = APIRouter()


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document for OCR processing
    Supports: PDF, PNG, JPG, JPEG, TIFF, BMP
    """
    # Validate file type
    allowed_extensions = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp']
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type: {file_ext}. Allowed: {', '.join(allowed_extensions)}"
        )
    
    # Read file content
    file_bytes = await file.read()
    file_size = len(file_bytes)
    
    # Validate file size (max 100MB)
    max_size = 100 * 1024 * 1024  # 100MB
    if file_size > max_size:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is 100MB"
        )
    
    # Create document record
    document = document_store.create_document(
        filename=file.filename,
        file_bytes=file_bytes,
        file_size=file_size
    )
    
    return document


@router.post("/upload-multiple")
async def upload_multiple_documents(files: List[UploadFile] = File(...)):
    """
    Upload multiple documents at once
    """
    results = []
    errors = []
    
    for file in files:
        try:
            file_ext = os.path.splitext(file.filename)[1].lower()
            allowed_extensions = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp']
            
            if file_ext not in allowed_extensions:
                errors.append({
                    'filename': file.filename,
                    'error': f"Unsupported file type: {file_ext}"
                })
                continue
            
            file_bytes = await file.read()
            file_size = len(file_bytes)
            
            document = document_store.create_document(
                filename=file.filename,
                file_bytes=file_bytes,
                file_size=file_size
            )
            results.append(document)
            
        except Exception as e:
            errors.append({
                'filename': file.filename,
                'error': str(e)
            })
    
    return {
        'uploaded': results,
        'errors': errors,
        'total_uploaded': len(results),
        'total_failed': len(errors)
    }


@router.get("/", response_model=DocumentListResponse)
async def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    status: Optional[str] = None
):
    """
    List all documents with pagination
    """
    result = document_store.list_documents(skip=skip, limit=limit, status=status)
    return result


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: str):
    """
    Get a specific document by ID
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.delete("/{document_id}")
async def delete_document(document_id: str):
    """
    Delete a document
    """
    success = document_store.delete_document(document_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": "Document deleted successfully"}


@router.get("/{document_id}/preview", response_model=TextPreviewResponse)
async def get_document_preview(document_id: str, max_chars: int = Query(500, ge=100, le=5000)):
    """
    Get a preview of the extracted text
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    text = document.get('extracted_text') or document.get('cleaned_text') or ''
    
    return {
        'document_id': document_id,
        'preview': text[:max_chars] + ('...' if len(text) > max_chars else ''),
        'total_characters': len(text),
        'total_words': len(text.split()),
        'total_pages': document.get('page_count', 0)
    }


@router.get("/{document_id}/download")
async def download_document(
    document_id: str, 
    format: str = Query("txt", regex="^(txt|markdown|json|original)$")
):
    """
    Download document in specified format
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    if format == "original":
        # Return original file
        file_path = document['file_path']
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Original file not found")
        return FileResponse(
            path=file_path,
            filename=document['filename'],
            media_type='application/octet-stream'
        )
    
    # Get text content
    text = document.get('cleaned_text') or document.get('extracted_text')
    if not text:
        raise HTTPException(status_code=400, detail="No text available for download")
    
    # Save and return file
    try:
        output_path = document_store.save_output_file(document_id, text, format)
        
        media_types = {
            'txt': 'text/plain',
            'markdown': 'text/markdown',
            'json': 'application/json'
        }
        
        original_name = document['filename'].rsplit('.', 1)[0]
        download_filename = f"{original_name}_cleaned.{format}"
        
        return FileResponse(
            path=output_path,
            filename=download_filename,
            media_type=media_types.get(format, 'text/plain')
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats/overview")
async def get_stats():
    """
    Get document storage statistics
    """
    return document_store.get_stats()
