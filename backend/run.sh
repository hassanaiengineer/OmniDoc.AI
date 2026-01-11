#!/bin/bash

# OmniDoc AI Backend Startup Script

echo "🚀 Starting OmniDoc AI Backend..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r requirements.txt --quiet

# Create necessary directories
mkdir -p uploads outputs

# Check for Tesseract
if ! command -v tesseract &> /dev/null; then
    echo "⚠️  Tesseract OCR not found. Please install it:"
    echo "   Ubuntu/Debian: sudo apt-get install tesseract-ocr"
    echo "   MacOS: brew install tesseract"
    echo "   Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki"
fi

# Check for Poppler (for pdf2image)
if ! command -v pdftoppm &> /dev/null; then
    echo "⚠️  Poppler not found. Please install it:"
    echo "   Ubuntu/Debian: sudo apt-get install poppler-utils"
    echo "   MacOS: brew install poppler"
    echo "   Windows: Download from http://blog.alivate.com.au/poppler-windows/"
fi

# Start the server
echo "✅ Starting FastAPI server on http://localhost:8000"
echo "📚 API Documentation: http://localhost:8000/docs"
echo ""

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
