"""CAN-Qwen3.5-IDS data contracts and feature pipeline."""

from .schema import AttackType, CANFrame, CANWindow, AlertOutput

__all__ = ["AttackType", "CANFrame", "CANWindow", "AlertOutput"]


def bitsandbytes_available() -> bool:
    """Optional native backend: importing the data pipeline never requires it."""
    try:
        import bitsandbytes  # noqa: F401
        from bitsandbytes.cextension import lib
        return bool(getattr(lib, "compiled_with_cuda", False))
    except (ImportError, OSError, RuntimeError):
        return False

