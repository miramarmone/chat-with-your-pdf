"""Server-side Gemini configuration."""
import os
import math
import re
import time
from google.genai import errors
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv(Path(__file__).with_name(".env"))
GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-2"


@lru_cache(maxsize=1)
def get_client():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Add GEMINI_API_KEY to the project .env file.")
    return genai.Client(api_key=key)


class GeminiQuotaError(RuntimeError):
    pass


# One server-side Gemini project is shared by all sessions of this local app.
_retry_after = {}


def _check_quota(model):
    remaining = _retry_after.get(model, 0) - time.monotonic()
    if remaining > 0:
        minutes = math.ceil(remaining / 60)
        raise GeminiQuotaError(f"Gemini reached its request limit. Try again in about {minutes} min.")


def gemini_request(model, fn, attempts=3):
    _check_quota(model)
    for attempt in range(attempts):
        try:
            return fn()
        except errors.APIError as error:
            if error.code == 429:
                payload = error.details if isinstance(error.details, dict) else {}
                details = payload.get("error", {}).get("details", [])
                for detail in details:
                    delay = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(detail.get("retryDelay", "")))
                    if delay:
                        _retry_after[model] = max(_retry_after.get(model, 0), time.monotonic() + float(delay[1]))
                        break
                _check_quota(model)
                raise GeminiQuotaError("Gemini reached its request limit. Please try again later.") from error
            if error.code not in (500, 502, 503, 504) or attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


