
import logging

from src.config import settings

from src.generation.gemini import (
    generate as generate_gemini,
)

from src.generation.ollama import (
    generate as generate_ollama,
)


logger = logging.getLogger(__name__)


ABSTENTION = (
    "I cannot determine this from the retrieved documents. "
    "Consult the current official publication and a qualified "
    "aviation/regulatory professional."
)


def generate(
    question: str,
    contexts: list[dict],
) -> str:
    """
    Generate an answer using the configured provider.

    Supported providers:
        - Gemini
        - Ollama

    If Gemini fails and fallback is enabled,
    Ollama is used automatically.
    """

    cfg = settings()

    provider = cfg.generation_provider

    # -----------------------------------------------------
    # 1. Direct Ollama generation
    # -----------------------------------------------------

    if provider == "ollama":

        logger.info(
            "GENERATION_PROVIDER_USED=OLLAMA"
        )

        return generate_ollama(
            question,
            contexts,
        )

    # -----------------------------------------------------
    # 2. Gemini generation with Ollama fallback
    # -----------------------------------------------------

    if provider == "gemini":

        try:

            logger.info(
                "Attempting Gemini generation: %s",
                cfg.gemini_model,
            )

            answer = generate_gemini(
                question,
                contexts,
            )

            logger.info(
                "GENERATION_PROVIDER_USED=GEMINI"
            )

            return answer

        except Exception as exc:

            logger.warning(
                "Gemini generation failed. Error type: %s",
                type(exc).__name__,
            )

            if not cfg.gemini_fallback_to_ollama:

                logger.error(
                    "Ollama fallback is disabled."
                )

                raise

            logger.warning(
                "GENERATION_PROVIDER_USED=OLLAMA_FALLBACK"
            )

            return generate_ollama(
                question,
                contexts,
            )

    # -----------------------------------------------------
    # 3. Unsupported provider
    # -----------------------------------------------------

    raise ValueError(
        f"Unsupported generation provider: {provider}"
    )
