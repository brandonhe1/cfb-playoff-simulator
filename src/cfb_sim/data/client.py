"""CollegeFootballData API client with an on-disk cache."""

import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

from cfb_sim.config import RAW_DIR, ROOT

BASE_URL = "https://api.collegefootballdata.com"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class CFBDError(RuntimeError):
    """The API could not return the requested data."""


class CFBDClient:
    def __init__(self, api_key: str | None = None, raw_dir: Path = RAW_DIR, retries: int = 6):
        load_dotenv(ROOT / ".env")
        self.api_key = api_key or os.getenv("CFBD_API_KEY", "").strip()
        self.raw_dir = raw_dir
        self.retries = retries

    def fetch(
        self,
        name: str,
        season: int,
        path: str,
        params: dict,
        refresh: bool = False,
        newer_than: datetime | None = None,
    ):
        """Return the response for one request, using data/raw/<season>/<name>.json if present.

        A saved file from before `newer_than` is downloaded again.
        """
        cache = self.raw_dir / str(season) / f"{name}.json"
        old = newer_than and cache.exists() and cache.stat().st_mtime < newer_than.timestamp()
        if cache.exists() and not refresh and not old:
            return json.loads(cache.read_text())

        data = self._get(path, params)
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so an interrupted run never leaves a half-written cache file.
        partial = cache.with_suffix(".tmp")
        partial.write_text(json.dumps(data))
        partial.replace(cache)
        return data

    def _get(self, path: str, params: dict):
        if not self.api_key:
            raise CFBDError("CFBD_API_KEY is not set. Copy .env.example to .env and add your key.")

        problem, wait = "", 0
        for attempt in range(self.retries):
            time.sleep(wait)
            wait = 2**attempt
            try:
                response = requests.get(
                    BASE_URL + path,
                    params=params,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=60,
                )
            except (requests.ConnectionError, requests.Timeout) as error:
                problem = type(error).__name__
                continue
            if response.ok:
                return response.json()
            problem = f"HTTP {response.status_code}"
            if response.status_code == 401:
                raise CFBDError("The API rejected CFBD_API_KEY (HTTP 401). Check the key in .env.")
            if response.status_code not in RETRY_STATUSES:
                break
            if response.status_code == 429:  # too many requests in a short time
                wait = 5 * 2**attempt
        raise CFBDError(f"GET {path} {params} failed: {problem}")
