"""
Cleaning Router for OmniDoc AI
Handles text cleaning requests (simple NLP and advanced Gemini)
"""

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from typing import Optional

from app.services import document_store, cleaning_service, gemini_service
from app.models.schemas import CleaningRequest, CleaningResponse, CleaningMode

router = APIRouter()


@router.post("/simple/{document_id}", response_model=CleaningResponse)
async def simple_clean(
    document_id: str,
    preserve_structure: bool = Query(True, description="Preserve document structure"),
    output_format: str = Query("txt", regex="^(txt|markdown|json)$")
):
    """
    Apply simple NLP preprocessing to clean OCR text
    No API key required
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    text = document.get('extracted_text')
    if not text:
        raise HTTPException(
            status_code=400, 
            detail="No extracted text available. Run OCR first."
        )
    
    # Apply simple cleaning
    result = cleaning_service.simple_clean(text, preserve_structure)
    cleaned_text = result['cleaned_text']
    
    # Convert format if needed
    if output_format == "markdown":
        cleaned_text = cleaning_service.convert_to_markdown(cleaned_text)
    elif output_format == "json":
        json_result = cleaning_service.convert_to_json_sections(cleaned_text)
        import json
        cleaned_text = json.dumps(json_result, indent=2)
    
    # Save cleaned text
    document_store.update_document(document_id, {'cleaned_text': cleaned_text})
    
    # Save output file
    output_path = document_store.save_output_file(document_id, cleaned_text, output_format)
    
    return {
        'document_id': document_id,
        'original_text': text,
        'cleaned_text': cleaned_text,
        'mode': CleaningMode.SIMPLE,
        'improvements': result['improvements'],
        'download_url': f"/api/documents/{document_id}/download?format={output_format}"
    }


@router.post("/advanced/{document_id}", response_model=CleaningResponse)
async def advanced_clean(
    document_id: str,
    gemini_api_key: str = Query(..., description="Your Gemini API key"),
    preserve_structure: bool = Query(True, description="Preserve document structure"),
    output_format: str = Query("txt", regex="^(txt|markdown|json)$")
):
    """
    Apply advanced AI-powered cleaning using Gemini 2.0 Flash
    Requires user's Gemini API key
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    text = document.get('extracted_text')
    if not text:
        raise HTTPException(
            status_code=400, 
            detail="No extracted text available. Run OCR first."
        )
    
    # Apply advanced cleaning with Gemini
    result = gemini_service.advanced_clean(
        text=text,
        api_key=gemini_api_key,
        preserve_meaning=True,
        output_format=output_format
    )
    
    if not result['success']:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini cleaning failed: {result.get('error', 'Unknown error')}"
        )
    
    cleaned_text = result['cleaned_text']
    
    # Save cleaned text
    document_store.update_document(document_id, {'cleaned_text': cleaned_text})
    
    # Save output file
    output_path = document_store.save_output_file(document_id, cleaned_text, output_format)
    
    return {
        'document_id': document_id,
        'original_text': text,
        'cleaned_text': cleaned_text,
        'mode': CleaningMode.ADVANCED,
        'improvements': result['improvements'],
        'download_url': f"/api/documents/{document_id}/download?format={output_format}"
    }


@router.post("/clean", response_model=CleaningResponse)
async def clean_document(request: CleaningRequest):
    """
    Generic cleaning endpoint that routes to simple or advanced
    """
    document = document_store.get_document(request.document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    text = document.get('extracted_text')
    if not text:
        raise HTTPException(
            status_code=400, 
            detail="No extracted text available. Run OCR first."
        )
    
    if request.mode == CleaningMode.ADVANCED:
        if not request.gemini_api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key required for advanced cleaning"
            )
        
        result = gemini_service.advanced_clean(
            text=text,
            api_key=request.gemini_api_key,
            preserve_meaning=True,
            output_format=request.output_format
        )
        
        if not result['success']:
            raise HTTPException(
                status_code=500,
                detail=f"Gemini cleaning failed: {result.get('error', 'Unknown error')}"
            )
        
        cleaned_text = result['cleaned_text']
        improvements = result['improvements']
    else:
        result = cleaning_service.simple_clean(text, request.preserve_structure)
        cleaned_text = result['cleaned_text']
        improvements = result['improvements']
        
        if request.output_format == "markdown":
            cleaned_text = cleaning_service.convert_to_markdown(cleaned_text)
        elif request.output_format == "json":
            json_result = cleaning_service.convert_to_json_sections(cleaned_text)
            import json
            cleaned_text = json.dumps(json_result, indent=2)
    
    # Save cleaned text
    document_store.update_document(request.document_id, {'cleaned_text': cleaned_text})
    
    # Save output file
    output_path = document_store.save_output_file(
        request.document_id, 
        cleaned_text, 
        request.output_format
    )
    
    return {
        'document_id': request.document_id,
        'original_text': text,
        'cleaned_text': cleaned_text,
        'mode': request.mode,
        'improvements': improvements,
        'download_url': f"/api/documents/{request.document_id}/download?format={request.output_format}"
    }


@router.get("/preview/{document_id}")
async def preview_cleaning(
    document_id: str,
    mode: str = Query("simple", regex="^(simple|advanced)$"),
    gemini_api_key: Optional[str] = None
):
    """
    Preview cleaning without saving (first 1000 chars)
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    text = document.get('extracted_text', '')[:1000]
    if not text:
        raise HTTPException(status_code=400, detail="No extracted text available")
    
    if mode == "advanced":
        if not gemini_api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key required for advanced cleaning preview"
            )
        result = gemini_service.advanced_clean(text, gemini_api_key)
        cleaned = result['cleaned_text'] if result['success'] else text
    else:
        result = cleaning_service.simple_clean(text)
        cleaned = result['cleaned_text']
    
    return {
        'document_id': document_id,
        'original_preview': text,
        'cleaned_preview': cleaned,
        'mode': mode
    }


@router.get("/compare/{document_id}")
async def compare_cleaning_modes(
    document_id: str,
    gemini_api_key: Optional[str] = None
):
    """
    Compare simple vs advanced cleaning results
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    text = document.get('extracted_text', '')[:2000]  # Use first 2000 chars for comparison
    if not text:
        raise HTTPException(status_code=400, detail="No extracted text available")
    
    # Simple cleaning
    simple_result = cleaning_service.simple_clean(text)
    
    # Advanced cleaning if API key provided
    advanced_result = None
    if gemini_api_key:
        advanced_result = gemini_service.advanced_clean(text, gemini_api_key)
    
    return {
        'document_id': document_id,
        'original': text,
        'simple': {
            'text': simple_result['cleaned_text'],
            'improvements': simple_result['improvements']
        },
        'advanced': {
            'text': advanced_result['cleaned_text'] if advanced_result and advanced_result['success'] else None,
            'improvements': advanced_result['improvements'] if advanced_result and advanced_result['success'] else [],
            'available': gemini_api_key is not None
        }
    }
