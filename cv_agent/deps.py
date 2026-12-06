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
