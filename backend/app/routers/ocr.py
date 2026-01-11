"""
OCR Router for OmniDoc AI
Handles OCR processing requests
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List

from app.services import document_store, ocr_service
from app.models.schemas import OCRRequest, OCRResponse, BatchOCRRequest, BatchOCRResponse

router = APIRouter()


@router.post("/process/{document_id}", response_model=OCRResponse)
async def process_document(document_id: str):
    """
    Process a document with OCR
    """
    # Get document
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Get file bytes
    file_bytes = document_store.get_document_bytes(document_id)
    if not file_bytes:
        raise HTTPException(status_code=404, detail="Document file not found")
    
    # Update status
    document_store.update_document(document_id, {'status': 'processing'})
    
    try:
        # Run OCR
        result = ocr_service.extract_text(file_bytes, document['filename'])
        
        # Update document
        document_store.update_document(document_id, {
            'status': 'completed',
            'extracted_text': result['text'],
            'page_count': result['page_count'],
            'confidence_score': result['confidence_score'],
            'metadata': result['metadata']
        })
        
        return {
            'document_id': document_id,
            'extracted_text': result['text'],
            'page_count': result['page_count'],
            'confidence_score': result['confidence_score'],
            'processing_time': result['processing_time'],
            'metadata': result['metadata']
        }
        
    except Exception as e:
        document_store.update_document(document_id, {'status': 'failed'})
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/process-batch", response_model=BatchOCRResponse)
async def process_batch(request: BatchOCRRequest):
    """
    Process multiple documents with OCR
    """
    results = []
    failed = 0
    
    for doc_id in request.document_ids:
        try:
            document = document_store.get_document(doc_id)
            if not document:
                failed += 1
                continue
            
            file_bytes = document_store.get_document_bytes(doc_id)
            if not file_bytes:
                failed += 1
                continue
            
            document_store.update_document(doc_id, {'status': 'processing'})
            
            result = ocr_service.extract_text(file_bytes, document['filename'])
            
            document_store.update_document(doc_id, {
                'status': 'completed',
                'extracted_text': result['text'],
                'page_count': result['page_count'],
                'confidence_score': result['confidence_score'],
                'metadata': result['metadata']
            })
            
            results.append({
                'document_id': doc_id,
                'extracted_text': result['text'],
                'page_count': result['page_count'],
                'confidence_score': result['confidence_score'],
                'processing_time': result['processing_time'],
                'metadata': result['metadata']
            })
            
        except Exception as e:
            document_store.update_document(doc_id, {'status': 'failed'})
            failed += 1
    
    return {
        'results': results,
        'total_processed': len(results),
        'failed': failed
    }


@router.post("/reprocess/{document_id}", response_model=OCRResponse)
async def reprocess_document(document_id: str):
    """
    Re-run OCR on a document (useful for different settings)
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Get file bytes
    file_bytes = document_store.get_document_bytes(document_id)
    if not file_bytes:
        raise HTTPException(status_code=404, detail="Document file not found")
    
    # Reset status
    document_store.update_document(document_id, {
        'status': 'processing',
        'extracted_text': None,
        'cleaned_text': None
    })
    
    try:
        result = ocr_service.extract_text(file_bytes, document['filename'])
        
        document_store.update_document(document_id, {
            'status': 'completed',
            'extracted_text': result['text'],
            'page_count': result['page_count'],
            'confidence_score': result['confidence_score'],
            'metadata': result['metadata']
        })
        
        return {
            'document_id': document_id,
            'extracted_text': result['text'],
            'page_count': result['page_count'],
            'confidence_score': result['confidence_score'],
            'processing_time': result['processing_time'],
            'metadata': result['metadata']
        }
        
    except Exception as e:
        document_store.update_document(document_id, {'status': 'failed'})
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status/{document_id}")
async def get_ocr_status(document_id: str):
    """
    Get OCR processing status for a document
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return {
        'document_id': document_id,
        'status': document['status'],
        'has_text': document.get('extracted_text') is not None,
        'page_count': document.get('page_count', 0),
        'confidence_score': document.get('confidence_score')
    }
