import logging
import threading

import qlib

from app.config import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_initialized = False


def ensure_qlib_init():
    """确保 Qlib 在当前进程中已初始化，多次调用安全"""
    global _initialized
    if _initialized:
        return

    with _lock:
        if _initialized:
            return

        try:
            settings = get_settings()
            qlib.init(
                provider_uri=settings.QLIB_DATA_DIR,
                region=settings.QLIB_REGION,
                joblib_backend="threading",
                n_jobs=4,
            )
            logger.info(f"Qlib 初始化成功，数据路径: {settings.QLIB_DATA_DIR}")
        except Exception as e:
            logger.warning(f"Qlib 初始化异常（可能已初始化）: {e}")

        _initialized = True
