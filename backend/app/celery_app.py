import celery.utils.sysinfo as _sysinfo
from celery import Celery
from app.config import get_settings

_original_load_average = _sysinfo.load_average

def _safe_load_average():
    try:
        return _original_load_average()
    except OSError:
        return (0.0, 0.0, 0.0)

_sysinfo.load_average = _safe_load_average

settings = get_settings()

celery_app = Celery(
    "quant_platform",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=False,
    task_track_started=True,
    worker_max_tasks_per_child=1,
    task_routes={
        "app.tasks.data_tasks.*": {"queue": "data"},
        "app.tasks.model_tasks.*": {"queue": "model"},
        "app.tasks.backtest_tasks.*": {"queue": "backtest"},
        "app.tasks.trading_tasks.*": {"queue": "trading"},
    },
)

celery_app.autodiscover_tasks([
    "app.tasks.data_tasks",
    "app.tasks.model_tasks",
    "app.tasks.backtest_tasks",
    "app.tasks.trading_tasks",
])
