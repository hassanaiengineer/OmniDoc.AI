"""
RAG Router for OmniDoc AI
Handles document indexing and question answering
"""

from fastapi import APIRouter, HTTPException, Query
from typing import List, Optional

from app.services import document_store, rag_service, gemini_service
from app.models.schemas import RAGRequest, RAGResponse, RAGIndexRequest, RAGIndexResponse

router = APIRouter()


@router.post("/index/{document_id}", response_model=RAGIndexResponse)
async def index_document(
    document_id: str,
    gemini_api_key: str = Query(..., description="Gemini API key for embeddings"),
    chunk_size: int = Query(1000, ge=200, le=4000)
):
    """
    Index a document for RAG retrieval
    """
    document = document_store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Use cleaned text if available, otherwise extracted text
    text = document.get('cleaned_text') or document.get('extracted_text')
    if not text:
        raise HTTPException(
            status_code=400,
            detail="No text available. Run OCR first."
        )
    
    # Create embedding function
    def embeddings_func(text_chunk: str) -> List[float]:
        return gemini_service.generate_embeddings(text_chunk, gemini_api_key)
    
    # Index document
    result = rag_service.index_document(
        document_id=document_id,
        text=text,
        filename=document['filename'],
        embeddings_func=embeddings_func,
        chunk_size=chunk_size
    )
    
    if not result['success']:
        raise HTTPException(status_code=500, detail=result.get('error', 'Indexing failed'))
    
    # Update document status
    document_store.update_document(document_id, {'rag_indexed': True})
    
    return {
        'indexed_documents': 1,
        'total_chunks': result['chunks_indexed'],
        'status': 'success'
    }


@router.post("/index-batch", response_model=RAGIndexResponse)
async def index_batch(
    request: RAGIndexRequest,
    gemini_api_key: str = Query(..., description="Gemini API key for embeddings"),
    chunk_size: int = Query(1000, ge=200, le=4000)
):
    """
    Index multiple documents for RAG retrieval
    """
    total_chunks = 0
    indexed_count = 0
    
    def embeddings_func(text_chunk: str) -> List[float]:
        return gemini_service.generate_embeddings(text_chunk, gemini_api_key)
    
    for doc_id in request.document_ids:
        document = document_store.get_document(doc_id)
        if not document:
            continue
        
        text = document.get('cleaned_text') or document.get('extracted_text')
        if not text:
            continue
        
        result = rag_service.index_document(
            document_id=doc_id,
            text=text,
            filename=document['filename'],
            embeddings_func=embeddings_func,
            chunk_size=chunk_size
        )
        
        if result['success']:
            total_chunks += result['chunks_indexed']
            indexed_count += 1
            document_store.update_document(doc_id, {'rag_indexed': True})
    
    return {
        'indexed_documents': indexed_count,
        'total_chunks': total_chunks,
        'status': 'success' if indexed_count > 0 else 'no_documents_indexed'
    }


@router.post("/query", response_model=RAGResponse)
async def query_documents(request: RAGRequest):
    """
    Query indexed documents using RAG
    """
    if not request.document_ids:
        raise HTTPException(status_code=400, detail="At least one document ID required")
    
    # Generate query embedding
    try:
        query_embedding = gemini_service.generate_query_embedding(
            request.query, 
            request.gemini_api_key
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to generate query embedding: {str(e)}"
        )
    
    # Search for relevant chunks
    search_results = rag_service.search(
        query_embedding=query_embedding,
        top_k=request.top_k,
        document_ids=request.document_ids
    )
    
    if not search_results:
        return {
            'answer': "No relevant information found in the indexed documents.",
            'sources': [],
            'confidence': 0.0,
            'document_references': []
        }
    
    # Build context from search results
    context = rag_service.get_context_for_query(search_results)
    
    # Generate answer using Gemini
    answer_result = gemini_service.answer_question(
        query=request.query,
        context=context,
        api_key=request.gemini_api_key,
        temperature=request.temperature,
        max_tokens=request.max_tokens
    )
    
    # Format sources
    sources = []
    doc_refs = set()
    for result in search_results:
        sources.append({
            'text': result['text'][:200] + '...' if len(result['text']) > 200 else result['text'],
            'filename': result['metadata'].get('filename', 'Unknown'),
            'section': result['metadata'].get('section', 'Unknown'),
            'page': result['metadata'].get('page'),
            'relevance_score': round(result['relevance_score'], 3)
        })
        doc_refs.add(result['metadata'].get('document_id', ''))
    
    # Calculate confidence
    avg_relevance = sum(r['relevance_score'] for r in search_results) / len(search_results)
    
    return {
        'answer': answer_result['answer'],
        'sources': sources,
        'confidence': round(avg_relevance, 3),
        'document_references': list(doc_refs)
    }


@router.delete("/index/{document_id}")
async def remove_from_index(document_id: str):
    """
    Remove a document from the RAG index
    """
    result = rag_service.delete_document(document_id)
    
    if result['success']:
        document_store.update_document(document_id, {'rag_indexed': False})
    
    return result


@router.get("/indexed")
async def get_indexed_documents():
    """
    Get list of all indexed documents
    """
    documents = rag_service.get_indexed_documents()
    return {
        'documents': documents,
        'total': len(documents)
    }


@router.get("/stats")
async def get_rag_stats():
    """
    Get RAG system statistics
    """
    return rag_service.get_stats()


@router.post("/chat")
async def chat_with_documents(
    query: str = Query(..., description="Your question"),
    document_ids: str = Query(..., description="Comma-separated document IDs"),
    gemini_api_key: str = Query(..., description="Gemini API key"),
    temperature: float = Query(0.3, ge=0, le=1),
    top_k: int = Query(5, ge=1, le=20)
):
    """
    Simple chat endpoint for RAG queries
    """
    doc_ids = [d.strip() for d in document_ids.split(',') if d.strip()]
    
    if not doc_ids:
        raise HTTPException(status_code=400, detail="No document IDs provided")
    
    request = RAGRequest(
        query=query,
        document_ids=doc_ids,
        gemini_api_key=gemini_api_key,
        temperature=temperature,
        top_k=top_k
    )
    
    return await query_documents(request)
