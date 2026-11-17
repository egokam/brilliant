from dataclasses import dataclass

from bot.core.config import Settings
from bot.core.database import NotificationStore
from bot.services.analysis_service import AnalysisService
from bot.services.engine import EnginePool


@dataclass(slots=True)
class AppContext:
    settings: Settings
    engine: EnginePool
    notifications: NotificationStore
    analysis: AnalysisService
