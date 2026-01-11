"""
RAG Service for OmniDoc AI
RAGFlow-style document intelligence with vector search
"""

import chromadb
from chromadb.config import Settings
from typing import Dict, Any, List, Optional
import hashlib
import re
import uuid
from datetime import datetime


class RAGService:
    """
    RAG (Retrieval-Augmented Generation) service for document Q&A
    Features:
    - OCR-aware chunking
    - Vector embeddings storage
    - Semantic search
    - Source citations
    - Multi-document support
    """

    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection_name = "omnidoc_documents"
        self._ensure_collection()

    def _ensure_collection(self):
        """
        Ensure the collection exists
        """
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"Error creating collection: {e}")
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )

    def chunk_text(
        self, 
        text: str, 
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        preserve_structure: bool = True
    ) -> List[Dict[str, Any]]:
        """
        OCR-aware text chunking that preserves document structure
        """
        chunks = []
        
        if preserve_structure:
            # Split by sections/pages first
            sections = self._split_by_structure(text)
            
            for section_idx, section in enumerate(sections):
                section_chunks = self._chunk_section(
                    section['text'], 
                    chunk_size, 
                    chunk_overlap
                )
                
                for chunk_idx, chunk_text in enumerate(section_chunks):
                    chunks.append({
                        'text': chunk_text,
                        'metadata': {
                            'section': section.get('title', f'Section {section_idx + 1}'),
                            'page': section.get('page', section_idx + 1),
                            'chunk_index': chunk_idx,
                            'total_chunks_in_section': len(section_chunks)
                        }
                    })
        else:
            # Simple chunking
            simple_chunks = self._simple_chunk(text, chunk_size, chunk_overlap)
            for idx, chunk_text in enumerate(simple_chunks):
                chunks.append({
                    'text': chunk_text,
                    'metadata': {
                        'chunk_index': idx,
                        'total_chunks': len(simple_chunks)
                    }
                })
        
        return chunks

    def _split_by_structure(self, text: str) -> List[Dict[str, Any]]:
        """
        Split text by structural elements (pages, sections)
        """
        sections = []
        
        # Split by page markers
        page_pattern = r'---\s*Page\s*(\d+)\s*---'
        page_splits = re.split(page_pattern, text)
        
        if len(page_splits) > 1:
            # Has page markers
            current_page = 1
            for i in range(0, len(page_splits), 2):
                if i == 0 and page_splits[i].strip():
                    sections.append({
                        'text': page_splits[i].strip(),
                        'page': 0,
                        'title': 'Header'
                    })
                elif i + 1 < len(page_splits):
                    page_num = int(page_splits[i]) if page_splits[i].isdigit() else current_page
                    content = page_splits[i + 1].strip() if i + 1 < len(page_splits) else ""
                    if content:
                        sections.append({
                            'text': content,
                            'page': page_num,
                            'title': f'Page {page_num}'
                        })
                    current_page = page_num + 1
        else:
            # No page markers, split by double newlines
            paragraphs = text.split('\n\n')
            current_section = []
            current_title = "Document"
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                # Check if it's a heading
                if para.isupper() and len(para) < 100:
                    if current_section:
                        sections.append({
                            'text': '\n\n'.join(current_section),
                            'page': len(sections) + 1,
                            'title': current_title
                        })
                        current_section = []
                    current_title = para.title()
                else:
                    current_section.append(para)
            
            if current_section:
                sections.append({
                    'text': '\n\n'.join(current_section),
                    'page': len(sections) + 1,
                    'title': current_title
                })
        
        return sections if sections else [{'text': text, 'page': 1, 'title': 'Document'}]

    def _chunk_section(
        self, 
        text: str, 
        chunk_size: int, 
        chunk_overlap: int
    ) -> List[str]:
        """
        Chunk a section while respecting sentence boundaries
        """
        if len(text) <= chunk_size:
            return [text] if text.strip() else []
        
        # Split by sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > chunk_size and current_chunk:
                # Save current chunk
                chunks.append(' '.join(current_chunk))
                
                # Start new chunk with overlap
                overlap_text = ' '.join(current_chunk[-2:]) if len(current_chunk) >= 2 else ''
                current_chunk = [overlap_text] if overlap_text else []
                current_length = len(overlap_text)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks

    def _simple_chunk(
        self, 
        text: str, 
        chunk_size: int, 
        chunk_overlap: int
    ) -> List[str]:
        """
        Simple character-based chunking with overlap
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            # Try to end at a sentence boundary
            if end < len(text):
                last_period = chunk.rfind('.')
                if last_period > chunk_size * 0.5:
                    chunk = chunk[:last_period + 1]
                    end = start + last_period + 1
            
            chunks.append(chunk.strip())
            start = end - chunk_overlap
        
        return chunks

    def index_document(
        self, 
        document_id: str,
        text: str,
        filename: str,
        embeddings_func,
        chunk_size: int = 1000
    ) -> Dict[str, Any]:
        """
        Index a document for RAG retrieval
        """
        # Chunk the text
        chunks = self.chunk_text(text, chunk_size=chunk_size)
        
        if not chunks:
            return {
                'success': False,
                'error': 'No chunks generated from document'
            }
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        embeddings = []
        
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{document_id}_chunk_{idx}"
            ids.append(chunk_id)
            documents.append(chunk['text'])
            
            metadata = {
                'document_id': document_id,
                'filename': filename,
                'chunk_index': idx,
                'total_chunks': len(chunks),
                'indexed_at': datetime.now().isoformat(),
                **chunk['metadata']
            }
            metadatas.append(metadata)
            
            # Generate embedding
            embedding = embeddings_func(chunk['text'])
            embeddings.append(embedding)
        
        # Add to collection
        try:
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings
            )
            
            return {
                'success': True,
                'document_id': document_id,
                'chunks_indexed': len(chunks),
                'message': f'Successfully indexed {len(chunks)} chunks'
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }

    def search(
        self, 
        query_embedding: List[float],
        top_k: int = 5,
        document_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant chunks
        """
        where_filter = None
        if document_ids:
            where_filter = {"document_id": {"$in": document_ids}}
        
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'relevance_score': 1 - results['distances'][0][i]  # Convert distance to similarity
                })
            
            return formatted_results
            
        except Exception as e:
            print(f"Search error: {e}")
            return []

    def get_context_for_query(
        self, 
        results: List[Dict[str, Any]],
        max_context_length: int = 4000
    ) -> str:
        """
        Build context string from search results
        """
        context_parts = []
        current_length = 0
        
        for result in results:
            text = result['text']
            metadata = result['metadata']
            
            # Add source reference
            source_ref = f"[Source: {metadata.get('filename', 'Unknown')} - {metadata.get('section', metadata.get('title', 'Unknown section'))}]"
            chunk_text = f"{source_ref}\n{text}\n"
            
            if current_length + len(chunk_text) > max_context_length:
                break
            
            context_parts.append(chunk_text)
            current_length += len(chunk_text)
        
        return "\n---\n".join(context_parts)

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        """
        Delete all chunks for a document
        """
        try:
            # Get all chunk IDs for this document
            results = self.collection.get(
                where={"document_id": document_id},
                include=["metadatas"]
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                return {
                    'success': True,
                    'deleted_chunks': len(results['ids'])
                }
            
            return {
                'success': True,
                'deleted_chunks': 0,
                'message': 'No chunks found for document'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }

    def get_indexed_documents(self) -> List[Dict[str, Any]]:
        """
        Get list of all indexed documents
        """
        try:
            results = self.collection.get(include=["metadatas"])
            
            # Group by document_id
            documents = {}
            for metadata in results['metadatas']:
                doc_id = metadata.get('document_id')
                if doc_id and doc_id not in documents:
                    documents[doc_id] = {
                        'document_id': doc_id,
                        'filename': metadata.get('filename', 'Unknown'),
                        'indexed_at': metadata.get('indexed_at'),
                        'total_chunks': metadata.get('total_chunks', 0)
                    }
            
            return list(documents.values())
            
        except Exception as e:
            print(f"Error getting indexed documents: {e}")
            return []

    def get_stats(self) -> Dict[str, Any]:
        """
        Get RAG system statistics
        """
        try:
            count = self.collection.count()
            documents = self.get_indexed_documents()
            
            return {
                'total_chunks': count,
                'total_documents': len(documents),
                'collection_name': self.collection_name
            }
        except Exception as e:
            return {
                'error': str(e)
            }


# Singleton instance
rag_service = RAGService()
