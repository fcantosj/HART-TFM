"""
Language configuration module for multilingual support.
Contains all prompts and templates in different languages.
"""

PROMPTS = {
    "es": {
        # QuestionGenerator prompts
        "info_retrieval": {
            "biography_query": "Proporciona un resumen biográfico detallado de {artist_name}, incluyendo sus obras de arte más importantes, trayectoria, logros, y aspectos personales relevantes.",
            "dossier_header": "DOSSIER DE INVESTIGACIÓN: {artist_name}",
            "section1_note": "Esta sección contiene información biográfica clave y contexto general sobre el artista.",
            "system_prompt": """
                Eres un editor jefe especializado en análisis estructurado de perfiles.

                Tu tarea es:
                - Extraer información del dossier.
                - Devolver exclusivamente un JSON válido.
                - Devuelve un único objeto JSON, no una lista.
                - No devolver explicaciones.
                - No devolver el esquema.
                - No añadir texto adicional.
            """,

            "user_prompt": """
                Aquí está el dossier de investigación para {artist_name}:

                {full_context_text}

                INSTRUCCIONES DE FORMATO:
                {format_instructions}
            """
        }
    }
}


def get_prompt(language: str, prompt_type: str) -> str:
    """
    Get a prompt template for a specific service and language.

    Args:
        language: Language code ('es' or 'en')
        prompt_type: Type of prompt within the info_retrieval service

    Returns:
        Prompt template string
    """
    if language not in PROMPTS:
        language = "es"  # Default to Spanish

    return PROMPTS[language]["info_retrieval"].get(prompt_type, "")


def get_fallback_questions(language: str) -> list:
    """Get fallback questions for a specific language."""
    if language not in PROMPTS:
        language = "es"

    return PROMPTS[language]["question_generator"]["fallback_questions"]
