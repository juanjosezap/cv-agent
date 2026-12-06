import time
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from cv_agent.config import Settings
from cv_agent.cv import Cv
from cv_agent.fit import FitAssessor
from cv_agent.notify import Notifier
from cv_agent.store import Store


@dataclass
class Deps:
    settings: Settings
    cv: Cv
    store: Store
    notifier: Notifier
    fit: FitAssessor
    chat_model: BaseChatModel


CV_TTL_SECONDS = 600


@dataclass
class Services:
    """Everything except the CV, so guards can run before the CV is loaded."""

    settings: Settings
    store: Store
    notifier: Notifier
    chat_model: BaseChatModel


_services: Services | None = None
_cached: tuple[float, Deps] | None = None


def build_services(settings: Settings) -> Services:
    global _services
    if _services is None:
        from langchain_openai import ChatOpenAI

        from cv_agent.notify import ResendNotifier
        from cv_agent.store.supabase import SupabaseStore

        if not (settings.supabase_url and settings.supabase_service_key and settings.resend_api_key):
            raise RuntimeError("SUPABASE_URL, SUPABASE_SERVICE_KEY and RESEND_API_KEY are required")
        _services = Services(
            settings=settings,
            store=SupabaseStore(settings.supabase_url, settings.supabase_service_key),
            notifier=ResendNotifier(settings.resend_api_key, settings.notify_from, settings.owner_email),
            chat_model=ChatOpenAI(model=settings.openai_model, streaming=True, stream_usage=True),
        )
    return _services


def build_deps(settings: Settings) -> Deps:
    """Deps with the CV loaded lazily and cached for 10 minutes. Raises CvUnavailable."""
    global _cached
    now = time.monotonic()
    if _cached is not None and now - _cached[0] < CV_TTL_SECONDS:
        return _cached[1]
    from cv_agent.cv import load_cv
    from cv_agent.fit import LLMFitAssessor

    svc = build_services(settings)
    cv = load_cv(settings.cv_source)
    deps = Deps(
        settings=settings,
        cv=cv,
        store=svc.store,
        notifier=svc.notifier,
        fit=LLMFitAssessor(svc.chat_model, cv, svc.store),
        chat_model=svc.chat_model,
    )
    _cached = (now, deps)
    return deps
