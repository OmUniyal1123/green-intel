"""
Extension singletons, created unbound and attached in the app factory.

Keeping them here (rather than at module scope in app.py) is what makes the
factory importable from tests without executing network, disk or model side
effects at import time.
"""

from __future__ import annotations

from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFProtect

from .model_service import ModelService

csrf = CSRFProtect()
limiter = Limiter(key_func=get_remote_address)
model_service = ModelService()
