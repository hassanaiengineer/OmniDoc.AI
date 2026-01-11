"""
Document Storage Service for OmniDoc AI
In-memory document management with file persistence
"""

import os
import json
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional
import shutil


class DocumentStore:
    """
    Document storage and management service
    Uses in-memory storage with JSON persistence
    """

    def __init__(
        self, 
        uploads_dir: str = "uploads",
        outputs_dir: str = "outputs",
        data_file: str = "documents.json"
    ):
        self.uploads_dir = uploads_dir
        self.outputs_dir = outputs_dir
        self.data_file = data_file
        self.documents: Dict[str, Dict[str, Any]] = {}
        
        # Create directories
        os.makedirs(uploads_dir, exist_ok=True)
        os.makedirs(outputs_dir, exist_ok=True)
        
        # Load existing data
        self._load_data()

    def _load_data(self):
        """
        Load documents from JSON file
        """
        try:
            if os.path.exists(self.data_file):
                with open(self.data_file, 'r') as f:
                    self.documents = json.load(f)
        except Exception as e:
            print(f"Error loading data: {e}")
            self.documents = {}

    def _save_data(self):
        """
        Save documents to JSON file
        """
        try:
            with open(self.data_file, 'w') as f:
                json.dump(self.documents, f, indent=2, default=str)
        except Exception as e:
            print(f"Error saving data: {e}")

    def create_document(
        self, 
        filename: str, 
        file_bytes: bytes,
        file_size: int
    ) -> Dict[str, Any]:
        """
        Create a new document record
        """
        doc_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        # Save file
        file_ext = filename.split('.')[-1] if '.' in filename else 'pdf'
        stored_filename = f"{doc_id}.{file_ext}"
        file_path = os.path.join(self.uploads_dir, stored_filename)
        
        with open(file_path, 'wb') as f:
            f.write(file_bytes)
        
        # Create document record
        document = {
            'id': doc_id,
            'filename': filename,
            'stored_filename': stored_filename,
            'file_path': file_path,
            'file_size': file_size,
            'page_count': 0,
            'status': 'pending',
            'created_at': timestamp,
            'updated_at': timestamp,
            'extracted_text': None,
            'cleaned_text': None,
            'confidence_score': None,
            'metadata': {},
            'rag_indexed': False
        }
        
        self.documents[doc_id] = document
        self._save_data()
        
        return document

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a document by ID
        """
        return self.documents.get(doc_id)

    def get_document_bytes(self, doc_id: str) -> Optional[bytes]:
        """
        Get document file bytes
        """
        doc = self.get_document(doc_id)
        if doc and os.path.exists(doc['file_path']):
            with open(doc['file_path'], 'rb') as f:
                return f.read()
        return None

    def update_document(self, doc_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Update a document
        """
        if doc_id not in self.documents:
            return None
        
        self.documents[doc_id].update(updates)
        self.documents[doc_id]['updated_at'] = datetime.now().isoformat()
        self._save_data()
        
        return self.documents[doc_id]

    def delete_document(self, doc_id: str) -> bool:
        """
        Delete a document
        """
        if doc_id not in self.documents:
            return False
        
        doc = self.documents[doc_id]
        
        # Delete file
        if os.path.exists(doc['file_path']):
            os.remove(doc['file_path'])
        
        # Delete from store
        del self.documents[doc_id]
        self._save_data()
        
        return True

    def list_documents(
        self, 
        skip: int = 0, 
        limit: int = 50,
        status: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        List all documents
        """
        docs = list(self.documents.values())
        
        if status:
            docs = [d for d in docs if d['status'] == status]
        
        # Sort by created_at descending
        docs.sort(key=lambda x: x['created_at'], reverse=True)
        
        total = len(docs)
        docs = docs[skip:skip + limit]
        
        return {
            'documents': docs,
            'total': total,
            'skip': skip,
            'limit': limit
        }

    def save_output_file(
        self, 
        doc_id: str, 
        content: str, 
        format: str = 'txt'
    ) -> str:
        """
        Save cleaned text to output file
        """
        doc = self.get_document(doc_id)
        if not doc:
            raise ValueError(f"Document {doc_id} not found")
        
        # Generate output filename
        original_name = doc['filename'].rsplit('.', 1)[0]
        output_filename = f"{original_name}_cleaned.{format}"
        output_path = os.path.join(self.outputs_dir, output_filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return output_path

    def get_stats(self) -> Dict[str, Any]:
        """
        Get storage statistics
        """
        docs = list(self.documents.values())
        
        total_size = sum(d.get('file_size', 0) for d in docs)
        status_counts = {}
        for doc in docs:
            status = doc.get('status', 'unknown')
            status_counts[status] = status_counts.get(status, 0) + 1
        
        return {
            'total_documents': len(docs),
            'total_size_bytes': total_size,
            'total_size_mb': round(total_size / (1024 * 1024), 2),
            'status_counts': status_counts,
            'rag_indexed': sum(1 for d in docs if d.get('rag_indexed', False))
        }


# Singleton instance
document_store = DocumentStore()
