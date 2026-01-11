"""
Gemini Service for OmniDoc AI
Advanced AI-powered text cleaning with Gemini 2.0 Flash
"""

import google.generativeai as genai
from typing import Dict, Any, Optional
import json
import re


class GeminiService:
    """
    Gemini 2.0 Flash integration for advanced text cleaning
    Users provide their own API keys - no token cost for the platform
    """

    def __init__(self):
        self.model_name = "gemini-2.0-flash"
        self.max_retries = 3

    def configure(self, api_key: str):
        """
        Configure Gemini with user's API key
        """
        genai.configure(api_key=api_key)

    def advanced_clean(
        self, 
        text: str, 
        api_key: str,
        preserve_meaning: bool = True,
        output_format: str = "text"
    ) -> Dict[str, Any]:
        """
        Use Gemini 2.0 Flash for intelligent text cleaning
        """
        self.configure(api_key)
        
        try:
            model = genai.GenerativeModel(self.model_name)
            
            # Build the cleaning prompt
            prompt = self._build_cleaning_prompt(text, preserve_meaning, output_format)
            
            # Generate cleaned text
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.1,  # Low temperature for accuracy
                    "top_p": 0.95,
                    "max_output_tokens": 8192,
                }
            )
            
            cleaned_text = response.text
            
            # Post-process the response
            cleaned_text = self._post_process(cleaned_text, output_format)
            
            # Analyze improvements
            improvements = self._analyze_improvements(text, cleaned_text)
            
            return {
                'cleaned_text': cleaned_text,
                'improvements': improvements,
                'model_used': self.model_name,
                'success': True,
                'stats': {
                    'original_length': len(text),
                    'cleaned_length': len(cleaned_text),
                    'improvement_count': len(improvements)
                }
            }
            
        except Exception as e:
            return {
                'cleaned_text': text,
                'improvements': [],
                'model_used': self.model_name,
                'success': False,
                'error': str(e)
            }

    def _build_cleaning_prompt(
        self, 
        text: str, 
        preserve_meaning: bool,
        output_format: str
    ) -> str:
        """
        Build the prompt for Gemini cleaning
        """
        base_prompt = f"""You are an expert OCR text cleaner. Your task is to clean and correct OCR-extracted text while maintaining its original meaning and structure.

IMPORTANT RULES:
1. Do NOT add any new information or content
2. Do NOT remove any meaningful content
3. Do NOT hallucinate or make up text
4. ONLY fix OCR errors, formatting issues, and improve readability
5. Preserve the original structure (headings, paragraphs, lists)

CLEANING TASKS:
1. Fix broken words that were split across lines
2. Correct obvious OCR recognition errors (e.g., 'rn' -> 'm', '0' -> 'o' in words)
3. Fix punctuation spacing issues
4. Merge improperly split sentences
5. Remove random artifacts and noise characters
6. Normalize whitespace and line breaks
7. Fix capitalization issues at sentence starts
8. Restore proper paragraph formatting
9. Fix common character substitutions (1/l, 0/O, etc.)
10. Remove repeated characters that are OCR errors

"""
        
        if output_format == "markdown":
            base_prompt += """
OUTPUT FORMAT: Return the text in clean Markdown format.
- Use ## for main headings
- Use ### for subheadings
- Use proper bullet points (-)
- Use proper numbered lists
- Preserve emphasis where appropriate
"""
        elif output_format == "json":
            base_prompt += """
OUTPUT FORMAT: Return the text as a JSON object with sections.
Structure: {"sections": [{"title": "...", "content": "..."}, ...]}
- Group related paragraphs into sections
- Identify natural section breaks
- Keep the JSON valid and parseable
"""
        else:
            base_prompt += """
OUTPUT FORMAT: Return clean plain text.
- Use clear paragraph breaks
- Maintain heading structure with blank lines
- Keep lists formatted clearly
"""
        
        base_prompt += f"""

Here is the OCR text to clean:

---START OF OCR TEXT---
{text}
---END OF OCR TEXT---

Return ONLY the cleaned text, no explanations or meta-commentary."""
        
        return base_prompt

    def _post_process(self, text: str, output_format: str) -> str:
        """
        Post-process Gemini's output
        """
        # Remove any meta-commentary that might have slipped through
        text = re.sub(r'^(Here is|Here\'s|Below is).*?:\s*\n', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\n(I hope this|Let me know|Is there anything).*$', '', text, flags=re.IGNORECASE)
        
        # Clean markdown artifacts if not markdown format
        if output_format == "text":
            # Remove markdown headers but keep the text
            text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
            # Remove bold/italic markers
            text = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', text)
            text = re.sub(r'_{1,2}([^_]+)_{1,2}', r'\1', text)
        
        # Normalize whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        
        return text.strip()

    def _analyze_improvements(self, original: str, cleaned: str) -> list:
        """
        Analyze what improvements were made
        """
        improvements = []
        
        # Check for various improvements
        if len(cleaned) != len(original):
            diff = len(original) - len(cleaned)
            if diff > 0:
                improvements.append(f"Removed {diff} characters of noise/artifacts")
            else:
                improvements.append(f"Restored {-diff} characters of missing text")
        
        # Check whitespace normalization
        orig_spaces = original.count('  ')
        clean_spaces = cleaned.count('  ')
        if orig_spaces > clean_spaces:
            improvements.append("Normalized excessive whitespace")
        
        # Check line breaks
        orig_breaks = original.count('\n\n\n')
        clean_breaks = cleaned.count('\n\n\n')
        if orig_breaks > clean_breaks:
            improvements.append("Fixed excessive line breaks")
        
        # Check for broken word fixes
        if re.search(r'\w-\n\w', original) and not re.search(r'\w-\n\w', cleaned):
            improvements.append("Merged hyphenated line breaks")
        
        # Check punctuation
        orig_punct_space = len(re.findall(r'\s[.,;:!?]', original))
        clean_punct_space = len(re.findall(r'\s[.,;:!?]', cleaned))
        if orig_punct_space > clean_punct_space:
            improvements.append("Fixed punctuation spacing")
        
        if not improvements:
            improvements.append("Text was already well-formatted")
        
        return improvements

    def generate_embeddings(self, text: str, api_key: str) -> list:
        """
        Generate embeddings using Gemini
        """
        self.configure(api_key)
        
        try:
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
        except Exception as e:
            raise Exception(f"Embedding generation failed: {str(e)}")

    def generate_query_embedding(self, query: str, api_key: str) -> list:
        """
        Generate embedding for a query
        """
        self.configure(api_key)
        
        try:
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=query,
                task_type="retrieval_query"
            )
            return result['embedding']
        except Exception as e:
            raise Exception(f"Query embedding generation failed: {str(e)}")

    def answer_question(
        self, 
        query: str, 
        context: str, 
        api_key: str,
        temperature: float = 0.3,
        max_tokens: int = 2048
    ) -> Dict[str, Any]:
        """
        Answer questions based on retrieved context (RAG)
        """
        self.configure(api_key)
        
        try:
            model = genai.GenerativeModel(self.model_name)
            
            prompt = f"""You are a helpful assistant answering questions based ONLY on the provided document context.

RULES:
1. Answer ONLY based on the provided context
2. If the answer is not in the context, say "I cannot find this information in the provided documents"
3. Be accurate and cite which part of the context supports your answer
4. Do not make up or hallucinate information
5. Be concise but comprehensive

CONTEXT FROM DOCUMENTS:
{context}

USER QUESTION: {query}

Provide a helpful, accurate answer based only on the context above:"""
            
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                }
            )
            
            return {
                'answer': response.text,
                'success': True,
                'model_used': self.model_name
            }
            
        except Exception as e:
            return {
                'answer': f"Error generating answer: {str(e)}",
                'success': False,
                'error': str(e)
            }


# Singleton instance
gemini_service = GeminiService()
