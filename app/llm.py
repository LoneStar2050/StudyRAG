"""Chat model factory: Gemini or OpenAI, picked with LLM_PROVIDER in .env."""
from langchain_core.language_models import BaseChatModel

from .config import Settings


def make_chat_model(settings: Settings, temperature: float | None = None) -> BaseChatModel:
    temp = settings.llm_temperature if temperature is None else temperature
    provider = settings.llm_provider.lower()

    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or the Render dashboard.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.openai_model, temperature=temp, api_key=settings.openai_api_key)

    if provider == "gemini":
        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set. Add it to .env or the Render dashboard.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model, temperature=temp, google_api_key=settings.google_api_key
        )

    raise RuntimeError(f"Unknown LLM_PROVIDER '{settings.llm_provider}'. Use 'gemini' or 'openai'.")
