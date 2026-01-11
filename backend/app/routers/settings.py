"""
Settings Router for OmniDoc AI
Handles user preferences and API key validation
"""

from fastapi import APIRouter, HTTPException, Query
import google.generativeai as genai

from app.models.schemas import SettingsRequest, SettingsResponse

router = APIRouter()

# In-memory settings store (for demo purposes)
settings_store = {
    'gemini_api_key': None,
    'default_language': 'eng',
    'auto_clean': False,
    'preserve_layout': True,
    'output_format': 'txt',
    'chunk_size': 1000,
    'rag_enabled': False
}


@router.get("/")
async def get_settings():
    """
    Get current settings
    """
    # Don't expose the full API key
    safe_settings = settings_store.copy()
    if safe_settings.get('gemini_api_key'):
        key = safe_settings['gemini_api_key']
        safe_settings['gemini_api_key'] = f"{key[:8]}...{key[-4:]}" if len(key) > 12 else "****"
        safe_settings['gemini_configured'] = True
    else:
        safe_settings['gemini_configured'] = False
    
    return safe_settings


@router.post("/")
async def update_settings(request: SettingsRequest):
    """
    Update settings
    """
    if request.gemini_api_key:
        settings_store['gemini_api_key'] = request.gemini_api_key
    if request.default_language:
        settings_store['default_language'] = request.default_language
    if request.auto_clean is not None:
        settings_store['auto_clean'] = request.auto_clean
    if request.preserve_layout is not None:
        settings_store['preserve_layout'] = request.preserve_layout
    if request.output_format:
        settings_store['output_format'] = request.output_format
    
    return {
        'settings': get_safe_settings(),
        'updated': True
    }


@router.post("/validate-gemini-key")
async def validate_gemini_key(api_key: str = Query(..., description="Gemini API key to validate")):
    """
    Validate a Gemini API key
    """
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.0-flash')
        
        # Try a simple request
        response = model.generate_content(
            "Say 'API key is valid' in exactly 4 words.",
            generation_config={
                "max_output_tokens": 20,
                "temperature": 0
            }
        )
        
        return {
            'valid': True,
            'message': 'API key is valid and working'
        }
        
    except Exception as e:
        error_msg = str(e).lower()
        
        if 'invalid' in error_msg or 'api key' in error_msg:
            return {
                'valid': False,
                'message': 'Invalid API key'
            }
        elif 'quota' in error_msg:
            return {
                'valid': True,
                'message': 'API key is valid but quota may be exceeded'
            }
        else:
            return {
                'valid': False,
                'message': f'Validation failed: {str(e)}'
            }


@router.post("/save-gemini-key")
async def save_gemini_key(api_key: str = Query(..., description="Gemini API key to save")):
    """
    Save Gemini API key after validation
    """
    # Validate first
    validation = await validate_gemini_key(api_key)
    
    if not validation['valid']:
        raise HTTPException(status_code=400, detail=validation['message'])
    
    settings_store['gemini_api_key'] = api_key
    
    return {
        'saved': True,
        'message': 'API key saved successfully'
    }


@router.delete("/gemini-key")
async def remove_gemini_key():
    """
    Remove saved Gemini API key
    """
    settings_store['gemini_api_key'] = None
    return {
        'removed': True,
        'message': 'API key removed'
    }


@router.get("/supported-languages")
async def get_supported_languages():
    """
    Get list of supported OCR languages
    """
    return {
        'languages': [
            {'code': 'eng', 'name': 'English'},
            {'code': 'spa', 'name': 'Spanish'},
            {'code': 'fra', 'name': 'French'},
            {'code': 'deu', 'name': 'German'},
            {'code': 'ita', 'name': 'Italian'},
            {'code': 'por', 'name': 'Portuguese'},
            {'code': 'rus', 'name': 'Russian'},
            {'code': 'chi_sim', 'name': 'Chinese (Simplified)'},
            {'code': 'chi_tra', 'name': 'Chinese (Traditional)'},
            {'code': 'jpn', 'name': 'Japanese'},
            {'code': 'kor', 'name': 'Korean'},
            {'code': 'ara', 'name': 'Arabic'},
            {'code': 'hin', 'name': 'Hindi'},
        ]
    }


@router.get("/output-formats")
async def get_output_formats():
    """
    Get available output formats
    """
    return {
        'formats': [
            {'id': 'txt', 'name': 'Plain Text', 'extension': '.txt'},
            {'id': 'markdown', 'name': 'Markdown', 'extension': '.md'},
            {'id': 'json', 'name': 'JSON', 'extension': '.json'},
        ]
    }


def get_safe_settings():
    """
    Get settings with masked API key
    """
    safe = settings_store.copy()
    if safe.get('gemini_api_key'):
        key = safe['gemini_api_key']
        safe['gemini_api_key'] = f"{key[:8]}...{key[-4:]}" if len(key) > 12 else "****"
        safe['gemini_configured'] = True
    else:
        safe['gemini_configured'] = False
    return safe
