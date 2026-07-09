#!/usr/bin/env python3
"""A small, dependency-free terminal dashboard for AI plan usage.

Tracks local coding CLIs (Claude Code, Codex, Grok, Gemini CLI, Qwen Code)
from their on-disk session data, and API-key providers (OpenRouter, Z.ai,
DeepSeek, Kimi/Moonshot) via their usage/balance endpoints. Providers are
auto-detected; API keys are read from environment variables and never stored.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import datetime as dt
import fcntl
import json
import os
import pathlib
import queue
import select
import shutil
import signal
import subprocess
import sys
import termios
import threading
import time
import tty
import urllib.error
import urllib.request
from collections import deque
from typing import Any


VERSION = "3.0.0"
HOME = pathlib.Path.home()
CACHE_DIR = pathlib.Path(os.environ.get("XDG_CACHE_HOME", HOME / ".cache")) / "ai-usage"
CONFIG_DIR = pathlib.Path(os.environ.get("XDG_CONFIG_HOME", HOME / ".config")) / "ai-usage"
CONFIG_FILE = CONFIG_DIR / "config.json"
CLAUDE_CACHE = CACHE_DIR / "claude-rate-limits.json"
CLAUDE_LOCK = CACHE_DIR / "claude-rate-limits.lock"
HISTORY_CACHE = CACHE_DIR / "history.json"
HISTORY_LOCK = CACHE_DIR / "history.lock"
TOKEN_HISTORY_CACHE = CACHE_DIR / "token-history.json"
TOKEN_HISTORY_LOCK = CACHE_DIR / "token-history.lock"
CODEX_SESSIONS = HOME / ".codex" / "sessions"
GROK_HOME = HOME / ".grok"
GROK_SESSIONS = GROK_HOME / "sessions"
GROK_LOG = GROK_HOME / "logs" / "unified.jsonl"
GEMINI_TMP = HOME / ".gemini" / "tmp"
QWEN_TMP = HOME / ".qwen" / "tmp"
HISTORY_RETENTION = 8 * 86400
HISTORY_SAMPLE_INTERVAL = 300
TOKEN_RETENTION = 8 * 86400
TOKEN_RANGES = {"15m": 900, "1h": 3600, "6h": 21600, "24h": 86400}
TOKEN_METRICS = ("rate", "cumulative", "context", "output", "cost", "spend")
# Standard API-equivalent prices in USD per 1M tokens as (input, cached
# input, output). Subscription usage is not billed this way; these rates make
# otherwise incomparable plan usage legible as an estimate. Unknown Codex
# models are excluded from the dollar figure.
OPENAI_PRICES = {
    "gpt-5.6-sol": (5.00, 0.50, 30.00),
    "gpt-5.6-terra": (2.50, 0.25, 15.00),
    "gpt-5.6-luna": (1.00, 0.10, 6.00),
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5": (1.25, 0.125, 10.00),
    "gpt-5-codex": (1.25, 0.125, 10.00),
}
# xAI list prices (docs.x.ai, July 2026). xAI publishes no cached-input rate;
# 25% of input matches its historical cache discount and OpenRouter's observed
# effective pricing. Unknown Grok models fall back to grok-4.5 rates.
GROK_PRICES = {
    "grok-4.5": (2.00, 0.50, 6.00),
    "grok-4.3": (1.25, 0.31, 2.50),
    "grok-4.20-0309-reasoning": (1.25, 0.31, 2.50),
    "grok-4.20-0309-non-reasoning": (1.25, 0.31, 2.50),
    "grok-build-0.1": (1.00, 0.25, 2.00),
}
GROK_DEFAULT_PRICE = GROK_PRICES["grok-4.5"]
# Google list prices (ai.google.dev, July 2026); cached input ~10% of input.
GEMINI_PRICES = {
    "gemini-3.5-flash": (1.50, 0.15, 9.00),
    "gemini-3.1-pro": (2.00, 0.20, 12.00),
    "gemini-2.5-pro": (1.25, 0.125, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.01, 0.40),
    "gemini-2.5-flash": (0.30, 0.03, 2.50),
}
# Price table per token-event provider; Claude events carry real reported cost
# instead, and Qwen Code's OAuth tier is free (left unpriced).
PRICE_TABLES = {"Codex": OPENAI_PRICES, "Grok": GROK_PRICES, "Gemini": GEMINI_PRICES}
DEFAULT_PRICES = {"Grok": GROK_DEFAULT_PRICE}
# Providers whose token events are read from local files (vs. polled APIs).
EVENT_PROVIDERS = ("Claude", "Codex", "Grok", "Gemini", "Qwen")
SPINNERS = "⣋⣙⣹⣸⣼⣴⣦⣧⣇⣏"
MOTTOS = (
    "Ship small. Verify everything.",
    "Make it work → make it clear → make it fast.",
    "The terminal is a canvas with a prompt.",
    "Stay curious. Keep the diff reviewable.",
)


@dataclasses.dataclass(frozen=True)
class ProviderSpec:
    slug: str                          # --provider argument name
    icon: str
    color: str                         # Palette attribute for status line icons
    kind: str                          # worker type: claude|codex|grok|chats|api
    env_keys: tuple[str, ...] = ()     # api providers: first set env var wins
    home: pathlib.Path | None = None   # chats providers: session root


PROVIDERS: dict[str, ProviderSpec] = {
    "Claude": ProviderSpec("claude", "◆", "purple", "claude"),
    "Codex": ProviderSpec("codex", "◈", "cyan", "codex"),
    "Grok": ProviderSpec("grok", "✕", "yellow", "grok"),
    "Gemini": ProviderSpec("gemini", "✦", "cyan", "chats", home=GEMINI_TMP),
    "Qwen": ProviderSpec("qwen", "❖", "green", "chats", home=QWEN_TMP),
    "OpenRouter": ProviderSpec("openrouter", "⊙", "purple", "api", env_keys=("OPENROUTER_API_KEY",)),
    "Z.ai": ProviderSpec("zai", "◎", "green", "api", env_keys=("ZAI_API_KEY", "ZHIPU_API_KEY")),
    "DeepSeek": ProviderSpec("deepseek", "◉", "cyan", "api", env_keys=("DEEPSEEK_API_KEY",)),
    "Kimi": ProviderSpec("kimi", "●", "yellow", "api", env_keys=("MOONSHOT_API_KEY", "KIMI_API_KEY")),
}


def provider_env(spec: ProviderSpec) -> str | None:
    return next((os.environ[key] for key in spec.env_keys if os.environ.get(key)), None)


def provider_detected(name: str) -> bool:
    spec = PROVIDERS[name]
    if spec.kind == "api":
        return provider_env(spec) is not None
    if spec.kind == "claude":
        return bool(shutil.which("claude")) or CLAUDE_CACHE.exists()
    if spec.kind == "codex":
        return bool(shutil.which("codex")) or CODEX_SESSIONS.is_dir()
    if spec.kind == "grok":
        return bool(shutil.which("grok")) or GROK_HOME.is_dir()
    if spec.kind == "chats":
        return spec.home is not None and spec.home.is_dir()
    return False


def detected_providers() -> tuple[str, ...]:
    return tuple(name for name in PROVIDERS if provider_detected(name))


@dataclasses.dataclass
class Window:
    label: str
    used: float
    resets_at: float | None = None
    group: str = ""


@dataclasses.dataclass
class Snapshot:
    provider: str
    status: str = "starting"
    plan: str = ""
    windows: list[Window] = dataclasses.field(default_factory=list)
    detail: str = "Connecting…"
    updated_at: float | None = None
    next_refresh_at: float | None = None
    extras: dict[str, Any] = dataclasses.field(default_factory=dict)


class Store:
    def __init__(self, providers: tuple[str, ...]) -> None:
        self._lock = threading.Lock()
        self._data = {name: Snapshot(name) for name in providers}

    def set(self, snapshot: Snapshot) -> None:
        with self._lock:
            self._data[snapshot.provider] = snapshot

    def get(self) -> dict[str, Snapshot]:
        with self._lock:
            return {name: dataclasses.replace(value, windows=list(value.windows), extras=dict(value.extras))
                    for name, value in self._data.items()}


@contextlib.contextmanager
def file_lock(path: pathlib.Path):
    """Serialize cache read/modify/write cycles across dashboard processes."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        handle = os.fdopen(fd, "r+")
    except BaseException:
        # fdopen never took ownership of fd, so close the raw fd ourselves.
        os.close(fd)
        raise
    # From here on, handle owns fd and closes it exactly once on exit. Do NOT
    # also os.close(fd): a double close can clobber an fd another thread has
    # since reused, raising EBADF in its os.fdopen.
    with handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_json_write(path: pathlib.Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, separators=(",", ":"))
            handle.write("\n")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def read_json(path: pathlib.Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clamp_percent(value: Any) -> float | None:
    number = as_number(value)
    return None if number is None else round(max(0.0, min(100.0, number)), 1)


def selected_fields(source: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {name: source[name] for name in names if source.get(name) is not None}


def merge_claude_cache(existing: dict[str, Any] | None, observation: dict[str, Any],
                       now: float) -> dict[str, Any]:
    """Merge account limits without allowing stale sessions to move a window backwards."""
    cached = dict(existing or {})
    old_limits = cached.get("rate_limits") if isinstance(cached.get("rate_limits"), dict) else {}
    new_limits = observation.get("rate_limits") if isinstance(observation.get("rate_limits"), dict) else {}
    merged_limits = dict(old_limits)
    rejected = 0
    accepted = False

    for key, new_item in new_limits.items():
        if not isinstance(new_item, dict):
            continue
        old_item = old_limits.get(key) if isinstance(old_limits.get(key), dict) else None
        new_used = clamp_percent(new_item.get("used_percentage"))
        new_reset = as_number(new_item.get("resets_at"))
        if new_used is None:
            continue
        reject = False
        if old_item:
            old_used = clamp_percent(old_item.get("used_percentage"))
            old_reset = as_number(old_item.get("resets_at"))
            if old_used is not None:
                same_window = old_reset is not None and new_reset is not None and old_reset == new_reset
                older_window = (old_reset is not None and new_reset is not None and
                                new_reset < old_reset and now < old_reset)
                reset_unknown = new_reset is None and old_reset is not None and now < old_reset
                if ((same_window and now < old_reset and new_used < old_used) or
                        older_window or (reset_unknown and new_used < old_used)):
                    reject = True
        if reject:
            rejected += 1
            continue
        merged_limits[key] = {
            "used_percentage": new_used,
            **({"resets_at": new_reset} if new_reset is not None else {}),
        }
        accepted = True

    if not merged_limits:
        return cached

    if accepted or not cached:
        for key in ("model", "model_id", "version", "context", "cost", "session", "mode"):
            if key in observation:
                cached[key] = observation[key]
        cached["captured_at"] = now
        cached["confidence"] = "live"
    cached["observed_at"] = now
    cached["rate_limits"] = merged_limits

    session_id = str(observation.get("session_id") or "unknown")
    sessions = cached.get("sessions") if isinstance(cached.get("sessions"), dict) else {}
    sessions = {
        key: value for key, value in sessions.items()
        if isinstance(value, dict) and now - (as_number(value.get("last_seen")) or 0) < 86400
    }
    sessions[session_id] = {
        "last_seen": now,
        "model": str(observation.get("model") or "Claude"),
        **({"project": observation["session"].get("project")}
           if isinstance(observation.get("session"), dict) and observation["session"].get("project") else {}),
    }
    cached["sessions"] = dict(sorted(
        sessions.items(), key=lambda item: as_number(item[1].get("last_seen")) or 0, reverse=True
    )[:20])
    cached["active_sessions"] = sum(
        1 for value in sessions.values() if now - (as_number(value.get("last_seen")) or 0) < 1800
    )
    if rejected:
        cached["rejected_replays"] = int(as_number(cached.get("rejected_replays")) or 0) + rejected
        cached["last_rejected_at"] = now
        cached["confidence"] = "replay rejected"
    return cached


SPARKS = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], width: int = 12) -> str:
    if not values:
        return ""
    if len(values) > width:
        values = [values[round(i * (len(values) - 1) / (width - 1))] for i in range(width)]
    low, high = min(values), max(values)
    if high <= low:
        return SPARKS[0] * len(values)
    return "".join(SPARKS[round((value - low) * (len(SPARKS) - 1) / (high - low))] for value in values)


class HistoryStore:
    def __init__(self, path: pathlib.Path = HISTORY_CACHE) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data = read_json(path) or {"version": 1, "series": {}}

    def enrich(self, snapshot: Snapshot) -> Snapshot:
        if not snapshot.windows or snapshot.status not in {"ready", "stale", "limited"}:
            return snapshot
        now = snapshot.updated_at or time.time()
        with self._lock:
            with file_lock(HISTORY_LOCK):
                disk = read_json(self.path)
                if isinstance(disk, dict):
                    self._data = disk
                series = self._data.setdefault("series", {})
                provider = series.setdefault(snapshot.provider, {})
                trends: dict[str, Any] = {}
                dirty = False
                for window in snapshot.windows:
                    key = f"{window.group}|{window.label}"
                    original = provider.setdefault(key, [])
                    points = [point for point in original if isinstance(point, dict) and
                              now - (as_number(point.get("at")) or 0) <= HISTORY_RETENTION]
                    dirty = dirty or len(points) != len(original)
                    last = points[-1] if points else None
                    if (not last or now - (as_number(last.get("at")) or 0) >= HISTORY_SAMPLE_INTERVAL or
                            as_number(last.get("resets_at")) != window.resets_at):
                        points.append({"at": now, "used": window.used, "resets_at": window.resets_at})
                        dirty = True
                    provider[key] = points[-4096:]
                    trends[key] = self._metrics(provider[key], window, now)
                if dirty:
                    atomic_json_write(self.path, self._data)
        snapshot.extras["trends"] = trends
        return snapshot

    @staticmethod
    def _metrics(points: list[dict[str, Any]], window: Window, now: float) -> dict[str, Any]:
        current = {"at": now, "used": window.used, "resets_at": window.resets_at}
        usable = [point for point in points if as_number(point.get("used")) is not None]
        if not usable or as_number(usable[-1].get("at")) != now:
            usable.append(current)
        values_24h = [as_number(p.get("used")) or 0 for p in usable
                      if now - (as_number(p.get("at")) or 0) <= 86400]
        values_7d = [as_number(p.get("used")) or 0 for p in usable]
        same_window = [p for p in usable if as_number(p.get("resets_at")) == window.resets_at]
        burn = None
        forecast = None
        if len(same_window) >= 2:
            first = same_window[0]
            hours = (now - (as_number(first.get("at")) or now)) / 3600
            delta = window.used - (as_number(first.get("used")) or window.used)
            if hours >= 1 / 60 and delta > 0:
                burn = round(delta / hours, 2)
                forecast = now + (100 - window.used) / burn * 3600 if burn else None
        hours_to_reset = ((window.resets_at - now) / 3600
                          if window.resets_at is not None and window.resets_at > now else None)
        safe_pace = round((100 - window.used) / hours_to_reset, 2) if hours_to_reset else None
        return {
            "spark_24h": sparkline(values_24h),
            "spark_7d": sparkline(values_7d),
            "burn_per_hour": burn,
            "safe_per_hour": safe_pace,
            "projected_exhaustion_at": forecast,
        }


class TokenHistoryStore:
    """Persistent response-level token events without transcript content."""

    def __init__(self, path: pathlib.Path = TOKEN_HISTORY_CACHE,
                 lock_path: pathlib.Path = TOKEN_HISTORY_LOCK) -> None:
        self.path = path
        self.lock_path = lock_path
        self._lock = threading.Lock()

    @staticmethod
    def _blank() -> dict[str, Any]:
        return {"version": 1, "events": {name: [] for name in EVENT_PROVIDERS},
                "claude_fingerprints": {}, "codex_cursors": {},
                "codex_backfilled": False, "grok_cursors": {},
                "grok_backfilled": False, "chat_cursors": {}}

    def _load(self) -> dict[str, Any]:
        data = read_json(self.path)
        if not isinstance(data, dict):
            return self._blank()
        for name in EVENT_PROVIDERS:
            data.setdefault("events", {}).setdefault(name, [])
        data.setdefault("claude_fingerprints", {})
        data.setdefault("codex_cursors", {})
        data.setdefault("codex_backfilled", False)
        data.setdefault("grok_cursors", {})
        data.setdefault("grok_backfilled", False)
        data.setdefault("chat_cursors", {})
        return data

    @staticmethod
    def _prune(data: dict[str, Any], now: float) -> None:
        # Response events are the permanent accounting ledger. Range queries
        # filter this list, while cursors below remain short-lived.
        events = data.get("events") if isinstance(data.get("events"), dict) else {}
        for provider in EVENT_PROVIDERS:
            values = events.get(provider) if isinstance(events.get(provider), list) else []
            events[provider] = [event for event in values if isinstance(event, dict)]
        data["events"] = events

    def record_claude(self, observation: dict[str, Any], now: float | None = None) -> bool:
        now = now or time.time()
        context = observation.get("context") if isinstance(observation.get("context"), dict) else {}
        usage = context.get("current_usage") if isinstance(context.get("current_usage"), dict) else {}
        if not usage:
            return False
        session = str(observation.get("session_id") or "unknown")
        cost = observation.get("cost") if isinstance(observation.get("cost"), dict) else {}
        fingerprint = json.dumps([
            cost.get("total_api_duration_ms"), context.get("total_input_tokens"),
            usage.get("input_tokens"), usage.get("output_tokens"),
            usage.get("cache_creation_input_tokens"), usage.get("cache_read_input_tokens"),
        ], separators=(",", ":"))
        fresh_input = as_number(usage.get("input_tokens")) or 0
        cached = ((as_number(usage.get("cache_creation_input_tokens")) or 0) +
                  (as_number(usage.get("cache_read_input_tokens")) or 0))
        output = as_number(usage.get("output_tokens")) or 0
        event = {
            "id": f"{session}:{fingerprint}", "at": now, "session": session,
            "input": fresh_input, "cached": cached, "output": output, "reasoning": 0,
            "total": fresh_input + cached + output,
            "context_tokens": as_number(context.get("total_input_tokens")) or fresh_input + cached,
            "context_size": as_number(context.get("context_window_size")),
            "context_percent": clamp_percent(context.get("used_percentage")),
            "cost": as_number(cost.get("total_cost_usd")),
        }
        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
                fingerprints = data["claude_fingerprints"]
                if fingerprints.get(session) == fingerprint:
                    return False
                fingerprints[session] = fingerprint
                data["events"]["Claude"].append(event)
                self._prune(data, now)
                atomic_json_write(self.path, data)
        return True

    @staticmethod
    def _codex_events_from_bytes(raw: bytes, session: str) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        model: str | None = None
        for line in raw.splitlines():
            if b'"token_count"' not in line and b'"turn_context"' not in line:
                continue
            try:
                value = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            payload = value.get("payload") if isinstance(value.get("payload"), dict) else {}
            if value.get("type") == "turn_context" and payload.get("model"):
                model = str(payload["model"])
                continue
            info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
            last = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else {}
            if payload.get("type") != "token_count" or not last:
                continue
            try:
                at = dt.datetime.fromisoformat(str(value.get("timestamp") or "").replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
            raw_input_tokens = as_number(last.get("input_tokens")) or 0
            cached = as_number(last.get("cached_input_tokens")) or 0
            input_tokens = max(0, raw_input_tokens - cached)
            output = as_number(last.get("output_tokens")) or 0
            reasoning = as_number(last.get("reasoning_output_tokens")) or 0
            total = as_number(last.get("total_tokens")) or input_tokens + output
            context_size = as_number(info.get("model_context_window"))
            events.append({
                "id": f"{session}:{value.get('timestamp')}:{total}", "at": at, "session": session,
                "input": input_tokens, "cached": cached, "output": output,
                "reasoning": reasoning, "total": total,
                "input_includes_cached": False,
                "context_tokens": raw_input_tokens, "context_size": context_size,
                "context_percent": round(raw_input_tokens / context_size * 100, 1) if context_size else None,
                "model": model,
            })
        return events

    def ingest_codex(self, now: float | None = None) -> int:
        now = now or time.time()
        current = dt.datetime.fromtimestamp(now, dt.timezone.utc)
        with self._lock:
            with file_lock(self.lock_path):
                cursors = dict(self._load().get("codex_cursors", {}))
        files: list[pathlib.Path] = []
        for offset in range(2):
            day = (current - dt.timedelta(days=offset)).date()
            directory = CODEX_SESSIONS / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
            if directory.is_dir():
                files.extend(directory.glob("*.jsonl"))

        discovered: list[dict[str, Any]] = []
        updates: dict[str, dict[str, Any]] = {}
        for path in files:
            key = str(path)
            try:
                size = path.stat().st_size
                previous = cursors.get(key) if isinstance(cursors.get(key), dict) else {}
                known = as_number(previous.get("offset"))
                if known is not None and int(known) == size:
                    continue
                start = int(known) if known is not None and known <= size else max(0, size - 2 * 1024 * 1024)
                with path.open("rb") as handle:
                    handle.seek(start)
                    raw = handle.read()
                if start and known is None:
                    split = raw.split(b"\n", 1)
                    raw = split[1] if len(split) == 2 else b""
                session = path.stem
                discovered.extend(self._codex_events_from_bytes(raw, session))
                updates[key] = {"offset": size, "seen_at": now}
            except OSError:
                continue

        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
                existing = {event.get("id") for event in data["events"]["Codex"] if isinstance(event, dict)}
                fresh = [event for event in discovered if event.get("id") not in existing]
                data["events"]["Codex"].extend(fresh)
                cursor_data = data["codex_cursors"]
                cursor_data.update(updates)
                data["codex_cursors"] = {
                    key: value for key, value in cursor_data.items()
                    if isinstance(value, dict) and now - (as_number(value.get("seen_at")) or 0) < TOKEN_RETENTION
                }
                self._prune(data, now)
                if fresh or updates:
                    atomic_json_write(self.path, data)
        return len(fresh)

    def backfill_codex(self, now: float | None = None) -> int:
        """One-time import of every locally retained Codex response event."""
        now = now or time.time()
        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
                if data.get("codex_backfilled"):
                    return 0
        discovered: list[dict[str, Any]] = []
        cursors: dict[str, dict[str, Any]] = {}
        paths = CODEX_SESSIONS.rglob("*.jsonl") if CODEX_SESSIONS.is_dir() else []
        for path in paths:
            try:
                raw = path.read_bytes()
                discovered.extend(self._codex_events_from_bytes(raw, path.stem))
                cursors[str(path)] = {"offset": len(raw), "seen_at": now}
            except OSError:
                continue
        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
                if data.get("codex_backfilled"):
                    return 0
                existing_events = {event.get("id"): event for event in data["events"]["Codex"]
                                   if isinstance(event, dict)}
                for event in discovered:
                    prior = existing_events.get(event.get("id"))
                    if prior is not None and not prior.get("model") and event.get("model"):
                        prior["model"] = event["model"]
                existing = set(existing_events)
                fresh = [event for event in discovered if event.get("id") not in existing]
                data["events"]["Codex"].extend(fresh)
                data["codex_cursors"].update(cursors)
                data["codex_backfilled"] = True
                atomic_json_write(self.path, data)
        return len(fresh)

    @staticmethod
    def _grok_session_meta(directory: pathlib.Path) -> tuple[str | None, float | None]:
        summary = read_json(directory / "summary.json") or {}
        signals = read_json(directory / "signals.json") or {}
        model = str(summary["current_model_id"]) if summary.get("current_model_id") else None
        return model, as_number(signals.get("contextWindowTokens"))

    @staticmethod
    def _grok_turn_events(raw: bytes, session: str, state: dict[str, Any], model: str | None,
                          context_size: float | None) -> list[dict[str, Any]]:
        """Fold streamed Grok update chunks into one event per completed turn.

        Grok logs a cumulative context-token count per chunk rather than a
        per-response usage split, so the split is estimated: output from
        streamed message/thought characters (~4 chars per token), the prior
        context as cache-read input, and the rest of the turn's context delta
        as fresh input. `state` carries the fold across incremental reads.
        """
        events: list[dict[str, Any]] = []
        for line in raw.splitlines():
            if b'"totalTokens"' not in line and b'"turn_completed"' not in line:
                continue
            try:
                value = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            params = value.get("params") if isinstance(value.get("params"), dict) else {}
            update = params.get("update") if isinstance(params.get("update"), dict) else {}
            meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
            tokens = as_number(meta.get("totalTokens"))
            at_ms = as_number(meta.get("agentTimestampMs"))
            at = at_ms / 1000 if at_ms else as_number(value.get("timestamp"))
            if tokens is not None:
                state["turn_tokens"] = max(as_number(state.get("turn_tokens")) or 0, tokens)
                if at is not None:
                    state["turn_at"] = at
            kind = update.get("sessionUpdate")
            if kind in ("agent_message_chunk", "agent_thought_chunk"):
                content = update.get("content") if isinstance(update.get("content"), dict) else {}
                text = content.get("text")
                if isinstance(text, str):
                    key = "turn_thought_chars" if kind == "agent_thought_chunk" else "turn_message_chars"
                    state[key] = (as_number(state.get(key)) or 0) + len(text)
            if kind != "turn_completed":
                continue
            turn_tokens = as_number(state.get("turn_tokens")) or 0
            turn_at = as_number(state.get("turn_at")) or at
            message_chars = as_number(state.get("turn_message_chars")) or 0
            thought_chars = as_number(state.get("turn_thought_chars")) or 0
            state["turn_tokens"] = 0
            state["turn_at"] = None
            state["turn_message_chars"] = 0
            state["turn_thought_chars"] = 0
            if not turn_tokens or turn_at is None:
                continue
            last_total = as_number(state.get("last_total")) or 0
            state["last_total"] = turn_tokens
            output = round((message_chars + thought_chars) / 4)
            fresh = max(0.0, turn_tokens - last_total - output)
            prompt = str(update.get("prompt_id") or meta.get("eventId") or f"{turn_at}:{turn_tokens}")
            events.append({
                "id": f"{session}:{prompt}", "at": turn_at, "session": session,
                "input": fresh, "cached": last_total, "output": output,
                "reasoning": round(thought_chars / 4),
                "total": last_total + fresh + output,
                "input_includes_cached": False,
                "context_tokens": turn_tokens, "context_size": context_size,
                "context_percent": round(turn_tokens / context_size * 100, 1) if context_size else None,
                **({"model": model} if model else {}),
            })
        return events

    def ingest_grok(self, now: float | None = None) -> int:
        now = now or time.time()
        if not GROK_SESSIONS.is_dir():
            return 0
        with self._lock:
            with file_lock(self.lock_path):
                cursors = dict(self._load().get("grok_cursors", {}))
        discovered: list[dict[str, Any]] = []
        updates: dict[str, dict[str, Any]] = {}
        for path in GROK_SESSIONS.glob("*/*/updates.jsonl"):
            key = str(path)
            try:
                size = path.stat().st_size
                previous = cursors.get(key) if isinstance(cursors.get(key), dict) else {}
                known = as_number(previous.get("offset"))
                if known is not None and int(known) == size:
                    continue
                start = int(known) if known is not None and known <= size else max(0, size - 2 * 1024 * 1024)
                with path.open("rb") as handle:
                    handle.seek(start)
                    raw = handle.read()
                if start and known is None:
                    split = raw.split(b"\n", 1)
                    raw = split[1] if len(split) == 2 else b""
                state = {
                    "last_total": as_number(previous.get("last_total")) or 0,
                    "turn_tokens": as_number(previous.get("turn_tokens")) or 0,
                    "turn_at": as_number(previous.get("turn_at")),
                }
                model, context_size = self._grok_session_meta(path.parent)
                discovered.extend(self._grok_turn_events(raw, path.parent.name, state, model, context_size))
                updates[key] = {"offset": size, "seen_at": now, **state}
            except OSError:
                continue

        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
                existing = {event.get("id") for event in data["events"]["Grok"] if isinstance(event, dict)}
                fresh = [event for event in discovered if event.get("id") not in existing]
                data["events"]["Grok"].extend(fresh)
                cursor_data = data["grok_cursors"]
                cursor_data.update(updates)
                data["grok_cursors"] = {
                    key: value for key, value in cursor_data.items()
                    if isinstance(value, dict) and now - (as_number(value.get("seen_at")) or 0) < TOKEN_RETENTION
                }
                self._prune(data, now)
                if fresh or updates:
                    atomic_json_write(self.path, data)
        return len(fresh)

    def backfill_grok(self, now: float | None = None) -> int:
        """One-time import of every locally retained Grok turn event."""
        now = now or time.time()
        with self._lock:
            with file_lock(self.lock_path):
                if self._load().get("grok_backfilled"):
                    return 0
        discovered: list[dict[str, Any]] = []
        cursors: dict[str, dict[str, Any]] = {}
        paths = GROK_SESSIONS.glob("*/*/updates.jsonl") if GROK_SESSIONS.is_dir() else []
        for path in paths:
            try:
                raw = path.read_bytes()
                state: dict[str, Any] = {"last_total": 0, "turn_tokens": 0, "turn_at": None}
                model, context_size = self._grok_session_meta(path.parent)
                discovered.extend(self._grok_turn_events(raw, path.parent.name, state, model, context_size))
                cursors[str(path)] = {"offset": len(raw), "seen_at": now, **state}
            except OSError:
                continue
        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
                if data.get("grok_backfilled"):
                    return 0
                existing = {event.get("id") for event in data["events"]["Grok"] if isinstance(event, dict)}
                fresh = [event for event in discovered if event.get("id") not in existing]
                data["events"]["Grok"].extend(fresh)
                data["grok_cursors"].update(cursors)
                data["grok_backfilled"] = True
                atomic_json_write(self.path, data)
        return len(fresh)

    def ingest_chat_sessions(self, provider: str, root: pathlib.Path,
                             now: float | None = None) -> int:
        """Gemini-CLI-family collectors: <root>/*/chats/*.json session files.

        Each session file is one JSON document with per-message token usage
        ({input, output, cached, thoughts, tool, total}); changed files are
        re-parsed in full and events dedupe by message id.
        """
        now = now or time.time()
        if not root.is_dir():
            return 0
        with self._lock:
            with file_lock(self.lock_path):
                cursors = dict(self._load().get("chat_cursors", {}))
        discovered: list[dict[str, Any]] = []
        updates: dict[str, dict[str, Any]] = {}
        for path in root.glob("*/chats/*.json"):
            key = str(path)
            try:
                stat = path.stat()
                signature = f"{stat.st_size}:{stat.st_mtime_ns}"
                previous = cursors.get(key) if isinstance(cursors.get(key), dict) else {}
                if previous.get("sig") == signature:
                    continue
                data = read_json(path) or {}
                session = str(data.get("sessionId") or path.stem)
                messages = data.get("messages") if isinstance(data.get("messages"), list) else []
                for message in messages:
                    if not isinstance(message, dict):
                        continue
                    tokens = message.get("tokens") if isinstance(message.get("tokens"), dict) else None
                    if not tokens:
                        continue
                    at = _iso_timestamp(message.get("timestamp"))
                    if at is None:
                        continue
                    raw_input = as_number(tokens.get("input")) or 0
                    cached = as_number(tokens.get("cached")) or 0
                    output = as_number(tokens.get("output")) or 0
                    thoughts = as_number(tokens.get("thoughts")) or 0
                    tool = as_number(tokens.get("tool")) or 0
                    total = as_number(tokens.get("total")) or raw_input + output + thoughts + tool
                    discovered.append({
                        "id": f"{session}:{message.get('id') or at}", "at": at, "session": session,
                        "input": max(0, raw_input - cached), "cached": cached,
                        "output": output + thoughts, "reasoning": thoughts, "total": total,
                        "input_includes_cached": False,
                        "context_tokens": raw_input, "context_size": None, "context_percent": None,
                        **({"model": str(message["model"])} if message.get("model") else {}),
                    })
                updates[key] = {"sig": signature, "seen_at": now}
            except OSError:
                continue

        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
                existing = {event.get("id") for event in data["events"][provider] if isinstance(event, dict)}
                fresh = [event for event in discovered if event.get("id") not in existing]
                data["events"][provider].extend(fresh)
                data["chat_cursors"].update(updates)
                self._prune(data, now)
                if fresh or updates:
                    atomic_json_write(self.path, data)
        return len(fresh)

    def daily_usage(self, provider: str, days: int = 31, now: float | None = None) -> dict[str, Any]:
        """Daily activity aggregates for one provider from the persisted event ledger."""
        now = now or time.time()
        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
        cutoff = now - days * 86400
        daily: dict[str, dict[str, Any]] = {}
        sessions: set[str] = set()
        for event in data["events"].get(provider, []):
            if not isinstance(event, dict):
                continue
            at = as_number(event.get("at")) or 0
            if at < cutoff:
                continue
            day = dt.datetime.fromtimestamp(at, dt.timezone.utc).date().isoformat()
            bucket = daily.setdefault(day, {"tokens": 0.0, "turns": 0, "sessions": set()})
            bucket["tokens"] += as_number(event.get("total")) or 0
            bucket["turns"] += 1
            session = str(event.get("session") or "unknown")
            bucket["sessions"].add(session)
            sessions.add(session)
        ordered = [
            {"date": key, "tokens": int(value["tokens"]), "turns": value["turns"],
             "sessions": len(value["sessions"])}
            for key, value in sorted(daily.items())
        ]
        today_date = dt.datetime.fromtimestamp(now, dt.timezone.utc).date()
        last_7d_cutoff = (today_date - dt.timedelta(days=6)).isoformat()
        active_days = {item["date"] for item in ordered if item["tokens"] > 0}
        streak = longest = running = 0
        for offset in range(days):
            if (today_date - dt.timedelta(days=offset)).isoformat() in active_days:
                streak += 1
            else:
                break
        previous: dt.date | None = None
        for key in sorted(active_days):
            current = dt.date.fromisoformat(key)
            running = running + 1 if previous and current == previous + dt.timedelta(days=1) else 1
            longest = max(longest, running)
            previous = current
        return {
            "source": "local sessions",
            "scope_days": days,
            "today_tokens": int(daily.get(today_date.isoformat(), {}).get("tokens", 0)),
            "last_7d_tokens": int(sum(item["tokens"] for item in ordered if item["date"] >= last_7d_cutoff)),
            "period_tokens": int(sum(item["tokens"] for item in ordered)),
            "turn_count": sum(item["turns"] for item in ordered),
            "session_count": len(sessions),
            "current_streak_days": streak,
            "longest_streak_days": longest,
            "peak_daily_tokens": max((item["tokens"] for item in ordered), default=0),
            "daily_spark": sparkline([float(item["tokens"]) for item in ordered[-14:]], 14),
            "daily": ordered,
        }

    @staticmethod
    def _normalized_input(provider: str, event: dict[str, Any]) -> float:
        value = as_number(event.get("input")) or 0
        if provider == "Codex" and event.get("input_includes_cached", True):
            value = max(0, value - (as_number(event.get("cached")) or 0))
        return value

    @staticmethod
    def _event_cost(provider: str, event: dict[str, Any]) -> float | None:
        table = PRICE_TABLES.get(provider)
        if table is None:
            return None
        model = str(event.get("model") or "")
        prices = table.get(model)
        if not prices:
            # Longest-prefix match tolerates dated/suffixed model ids.
            prices = next((table[key] for key in sorted(table, key=len, reverse=True)
                           if model.startswith(key)), None)
        prices = prices or DEFAULT_PRICES.get(provider)
        if not prices:
            return None
        input_price, cached_price, output_price = prices
        return (TokenHistoryStore._normalized_input(provider, event) * input_price +
                (as_number(event.get("cached")) or 0) * cached_price +
                (as_number(event.get("output")) or 0) * output_price) / 1_000_000

    @staticmethod
    def _event_costs(provider: str, events: list[dict[str, Any]]) -> dict[str, float]:
        """Estimated USD per event id, using session cost deltas for Claude."""
        session_models = {
            str(event.get("session") or "unknown"): str(event["model"])
            for event in events if event.get("model")
        }
        costs: dict[str, float] = {}
        claude_cost: dict[str, float] = {}
        for event in events:
            if provider != "Claude" and not event.get("model"):
                inferred = session_models.get(str(event.get("session") or "unknown"))
                if inferred:
                    event = {**event, "model": inferred}
            cost = TokenHistoryStore._event_cost(provider, event)
            if provider == "Claude":
                cumulative = as_number(event.get("cost"))
                session = str(event.get("session") or "unknown")
                previous = claude_cost.get(session, 0.0)
                if cumulative is not None:
                    cost = max(0.0, cumulative - previous)
                    claude_cost[session] = max(previous, cumulative)
            if cost is not None:
                costs[str(event.get("id"))] = cost
        return costs

    def usage_totals(self, providers: tuple[str, ...], now: float | None = None) -> dict[str, Any]:
        """Rolling 24h and permanent tracked token/cost totals."""
        now = now or time.time()
        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
        all_events: list[tuple[str, dict[str, Any]]] = []
        for provider in providers:
            all_events.extend((provider, event) for event in data["events"].get(provider, [])
                              if isinstance(event, dict))
        all_events.sort(key=lambda pair: as_number(pair[1].get("at")) or 0)
        session_models = {
            (provider, str(event.get("session") or "unknown")): str(event["model"])
            for provider, event in all_events
            if provider != "Claude" and event.get("model")
        }
        totals = {
            "24h": {key: 0.0 for key in ("tokens", "input", "cached", "output", "reasoning", "cost")},
            "total": {key: 0.0 for key in ("tokens", "input", "cached", "output", "reasoning", "cost")},
        }
        claude_cost: dict[str, float] = {}
        priced = 0
        unpriced = 0
        for provider, event in all_events:
            if provider != "Claude" and not event.get("model"):
                inferred = session_models.get((provider, str(event.get("session") or "unknown")))
                if inferred:
                    event = {**event, "model": inferred}
            at = as_number(event.get("at")) or 0
            buckets = [totals["total"]]
            if at >= now - 86400:
                buckets.append(totals["24h"])
            for bucket in buckets:
                bucket["tokens"] += as_number(event.get("total")) or 0
                bucket["input"] += self._normalized_input(provider, event)
                for key in ("cached", "output", "reasoning"):
                    bucket[key] += as_number(event.get(key)) or 0
            cost = self._event_cost(provider, event)
            if provider == "Claude":
                cumulative = as_number(event.get("cost"))
                session = str(event.get("session") or "unknown")
                previous = claude_cost.get(session, 0.0)
                if cumulative is not None:
                    cost = max(0.0, cumulative - previous)
                    claude_cost[session] = max(previous, cumulative)
            if cost is None:
                unpriced += 1
                continue
            priced += 1
            totals["total"]["cost"] += cost
            if at >= now - 86400:
                totals["24h"]["cost"] += cost
        return {**totals, "priced_events": priced, "unpriced_events": unpriced,
                "estimate": True}

    def _all_events(self, provider: str) -> list[dict[str, Any]]:
        with self._lock:
            with file_lock(self.lock_path):
                data = self._load()
        return sorted(
            [event for event in data.get("events", {}).get(provider, []) if isinstance(event, dict)],
            key=lambda event: as_number(event.get("at")) or 0,
        )

    def events_in_range(self, provider: str, range_name: str = "1h",
                        now: float | None = None) -> list[dict[str, Any]]:
        """Sorted token events for one provider within now-seconds..now (same filter as summary)."""
        now = now or time.time()
        seconds = TOKEN_RANGES.get(range_name, TOKEN_RANGES["1h"])
        return [event for event in self._all_events(provider)
                if now - seconds <= (as_number(event.get("at")) or 0) <= now + 1]

    def summary(self, provider: str, range_name: str = "1h", metric: str = "rate",
                now: float | None = None, buckets: int = 36) -> dict[str, Any]:
        now = now or time.time()
        seconds = TOKEN_RANGES.get(range_name, TOKEN_RANGES["1h"])
        metric = metric if metric in TOKEN_METRICS else "rate"
        all_events = self._all_events(provider)
        # Costs are computed over the full ledger so Claude's per-session
        # cumulative-cost baselines are right even for narrow ranges.
        costs = self._event_costs(provider, all_events)
        events = [event for event in all_events
                  if now - seconds <= (as_number(event.get("at")) or 0) <= now + 1]
        bucket_count = max(12, min(48, buckets))
        bucket_seconds = seconds / bucket_count
        totals = {key: 0.0 for key in ("total", "input", "cached", "output", "reasoning")}
        rate_values = [0.0] * bucket_count
        output_values = [0.0] * bucket_count
        context_values = [0.0] * bucket_count
        cost_values = [0.0] * bucket_count
        priced = False
        sessions: set[str] = set()
        for event in events:
            at = as_number(event.get("at")) or now
            index = min(bucket_count - 1, max(0, int((at - (now - seconds)) / bucket_seconds)))
            for key in totals:
                value = as_number(event.get(key)) or 0
                if (provider == "Codex" and key == "input" and
                        event.get("input_includes_cached", True)):
                    value = max(0, value - (as_number(event.get("cached")) or 0))
                totals[key] += value
            rate_values[index] += as_number(event.get("total")) or 0
            output_values[index] += as_number(event.get("output")) or 0
            context_values[index] = max(context_values[index], as_number(event.get("context_percent")) or 0)
            cost = costs.get(str(event.get("id")))
            if cost is not None:
                cost_values[index] += cost
                priced = True
            sessions.add(str(event.get("session") or "unknown"))
        rate_values = [value / bucket_seconds * 60 for value in rate_values]
        cumulative_values: list[float] = []
        running = 0.0
        for value in rate_values:
            running += value * bucket_seconds / 60
            cumulative_values.append(running)
        spend_values: list[float] = []
        running = 0.0
        for value in cost_values:
            running += value
            spend_values.append(running)
        last_context = 0.0
        for index, value in enumerate(context_values):
            if value:
                last_context = value
            elif last_context:
                context_values[index] = last_context
        values = {
            "rate": rate_values, "cumulative": cumulative_values,
            "context": context_values, "output": output_values,
            "cost": cost_values, "spend": spend_values,
        }[metric]
        active_minutes = max(1.0, min(seconds, now - (as_number(events[0].get("at")) or now)) / 60) if events else 0
        prompt_tokens = totals["input"] + totals["cached"]
        return {
            "provider": provider, "range": range_name, "metric": metric,
            "events": len(events), "sessions": len(sessions), "bucket_seconds": bucket_seconds,
            "values": [round(value, 4 if metric in ("cost", "spend") else 2) for value in values],
            "total_tokens": round(totals["total"]), "input_tokens": round(totals["input"]),
            "cached_tokens": round(totals["cached"]), "output_tokens": round(totals["output"]),
            "reasoning_tokens": round(totals["reasoning"]),
            "cost_usd": round(sum(cost_values), 2) if priced else None,
            "cache_hit_percent": round(totals["cached"] / prompt_tokens * 100, 1) if prompt_tokens else 0.0,
            "output_per_input": round(totals["output"] / totals["input"], 2) if totals["input"] else 0.0,
            "average_tokens_per_minute": round(totals["total"] / active_minutes, 1) if active_minutes else 0,
            "peak_tokens_per_minute": round(max(rate_values), 1) if rate_values else 0,
            "latest_context_percent": round(context_values[-1], 1) if context_values else 0,
            "updated_at": max((as_number(event.get("at")) or 0 for event in events), default=None),
        }


def claude_statusline() -> int:
    """Capture only safe rate-limit fields from Claude's status-line JSON."""
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, OSError):
        return 0

    model = payload.get("model") if isinstance(payload.get("model"), dict) else {}
    limits = payload.get("rate_limits") if isinstance(payload.get("rate_limits"), dict) else {}
    safe_limits: dict[str, dict[str, float]] = {}
    for key in ("five_hour", "seven_day"):
        source = limits.get(key)
        if not isinstance(source, dict):
            continue
        used = as_number(source.get("used_percentage"))
        reset = as_number(source.get("resets_at"))
        if used is None:
            continue
        safe_limits[key] = {"used_percentage": round(max(0.0, min(100.0, used)), 1)}
        if reset is not None:
            safe_limits[key]["resets_at"] = reset

    context = payload.get("context_window") if isinstance(payload.get("context_window"), dict) else {}
    current_usage = context.get("current_usage") if isinstance(context.get("current_usage"), dict) else {}
    cost = payload.get("cost") if isinstance(payload.get("cost"), dict) else {}
    effort = payload.get("effort") if isinstance(payload.get("effort"), dict) else {}
    thinking = payload.get("thinking") if isinstance(payload.get("thinking"), dict) else {}
    workspace = payload.get("workspace") if isinstance(payload.get("workspace"), dict) else {}
    repo = workspace.get("repo") if isinstance(workspace.get("repo"), dict) else {}
    current_dir = workspace.get("current_dir")
    project = pathlib.Path(str(current_dir)).name if current_dir else None
    observation = {
        "model": str(model.get("display_name") or "Claude"),
        "model_id": model.get("id"),
        "version": payload.get("version"),
        "session_id": payload.get("session_id"),
        "rate_limits": safe_limits,
        "context": {
            **selected_fields(context, (
                "context_window_size", "used_percentage", "remaining_percentage",
                "total_input_tokens", "total_output_tokens",
            )),
            "current_usage": selected_fields(current_usage, (
                "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
            )),
            "exceeds_200k_tokens": payload.get("exceeds_200k_tokens"),
        },
        "cost": selected_fields(cost, (
            "total_cost_usd", "total_duration_ms", "total_api_duration_ms",
            "total_lines_added", "total_lines_removed",
        )),
        "session": {
            **({"name": payload.get("session_name")} if payload.get("session_name") else {}),
            **({"project": project} if project else {}),
            **({"repo": repo.get("name")} if repo.get("name") else {}),
        },
        "mode": {
            **({"effort": effort.get("level")} if effort.get("level") else {}),
            **({"thinking": bool(thinking.get("enabled"))} if "enabled" in thinking else {}),
        },
    }

    now = time.time()
    TokenHistoryStore().record_claude(observation, now)
    cached = read_json(CLAUDE_CACHE) or {}
    if safe_limits:
        with file_lock(CLAUDE_LOCK):
            cached = merge_claude_cache(read_json(CLAUDE_CACHE), observation, now)
            atomic_json_write(CLAUDE_CACHE, cached)

    context_used = as_number(context.get("used_percentage"))
    pieces = [f"\033[38;5;141m◆ {model.get('display_name') or 'Claude'}\033[0m"]
    display_limits = safe_limits or (cached.get("rate_limits") if isinstance(cached.get("rate_limits"), dict) else {})
    for key, label in (("five_hour", "5h"), ("seven_day", "7d")):
        item = display_limits.get(key)
        used = as_number(item.get("used_percentage")) if isinstance(item, dict) else None
        if used is not None:
            pieces.append(f"{label} {used:.0f}%")
    if context_used is not None:
        pieces.append(f"ctx {context_used:.0f}%")
    print("  ·  ".join(pieces))
    return 0


def claude_auth_state() -> str:
    exe = shutil.which("claude")
    if not exe:
        return "missing"
    try:
        proc = subprocess.run(
            [exe, "auth", "status", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            check=False,
        )
        data = json.loads(proc.stdout or "{}")
        return "ready" if data.get("loggedIn") else "logged-out"
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return "unknown"


def parse_claude_cache(data: dict[str, Any] | None, auth: str) -> Snapshot:
    now = time.time()
    limits = data.get("rate_limits") if isinstance(data, dict) else None
    windows: list[Window] = []
    if isinstance(limits, dict):
        for key, label in (("five_hour", "5 hour"), ("seven_day", "7 day")):
            item = limits.get(key)
            if not isinstance(item, dict):
                continue
            used = as_number(item.get("used_percentage"))
            if used is not None:
                windows.append(Window(label, round(max(0.0, min(100.0, used)), 1), as_number(item.get("resets_at"))))

    captured = as_number(data.get("captured_at")) if isinstance(data, dict) else None
    model = str(data.get("model") or "Claude model") if isinstance(data, dict) else "Claude model"
    extras: dict[str, Any] = {}
    if isinstance(data, dict):
        for key in ("context", "cost", "session", "mode"):
            if isinstance(data.get(key), dict):
                extras[key] = data[key]
        extras.update({
            "descriptor_label": "model",
            "confidence": str(data.get("confidence") or "cached"),
            "active_sessions": int(as_number(data.get("active_sessions")) or 0),
            "rejected_replays": int(as_number(data.get("rejected_replays")) or 0),
            "last_rejected_at": as_number(data.get("last_rejected_at")),
            "version": data.get("version"),
            "model_id": data.get("model_id"),
        })
    if windows:
        age = max(0.0, now - (captured or now))
        stale = age > 900
        detail = "Last Claude response" if stale else "Live from Claude status line"
        if extras.get("confidence") == "replay rejected":
            detail += " · stale replay blocked"
        if auth == "logged-out":
            detail += " · currently logged out"
        return Snapshot("Claude", "stale" if stale else "ready", model, windows, detail, captured, extras=extras)
    if auth == "missing":
        detail = "Claude CLI not found"
    elif auth == "logged-out":
        detail = "Run `claude auth login`, then send one message"
    else:
        detail = "Send one Claude message to seed plan usage"
    return Snapshot("Claude", "waiting", model, [], detail, captured, extras=extras)


class ClaudeWorker(threading.Thread):
    def __init__(self, store: Store, stop: threading.Event, refresh: threading.Event,
                 paused: threading.Event, history: HistoryStore) -> None:
        super().__init__(name="claude-usage", daemon=True)
        self.store = store
        self.stop = stop
        self.refresh = refresh
        self.paused = paused
        self.history = history

    def run(self) -> None:
        auth = "unknown"
        checked = 0.0
        while not self.stop.is_set():
            if self.paused.is_set():
                self.stop.wait(0.25)
                continue
            if time.monotonic() - checked > 60 or self.refresh.is_set():
                auth = claude_auth_state()
                checked = time.monotonic()
            self.store.set(self.history.enrich(parse_claude_cache(read_json(CLAUDE_CACHE), auth)))
            self.refresh.clear()
            self.stop.wait(1.0)


class AppServer:
    def __init__(self) -> None:
        self.proc: subprocess.Popen[str] | None = None
        self.messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self.notifications: queue.Queue[dict[str, Any]] = queue.Queue()
        self.ids = 0
        self.reader: threading.Thread | None = None
        self.errors: deque[str] = deque(maxlen=4)

    def start(self) -> None:
        exe = shutil.which("codex")
        if not exe:
            raise RuntimeError("Codex CLI not found")
        self.proc = subprocess.Popen(
            [exe, "app-server", "--listen", "stdio://"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.reader = threading.Thread(target=self._read, name="codex-app-server-reader", daemon=True)
        self.reader.start()
        threading.Thread(target=self._read_errors, name="codex-app-server-errors", daemon=True).start()
        self.request("initialize", {
            "clientInfo": {"name": "ai_usage", "title": "AI Usage Terminal", "version": VERSION}
        }, timeout=10)
        self.send({"method": "initialized", "params": {}})

    def _read(self) -> None:
        assert self.proc and self.proc.stdout
        try:
            for line in self.proc.stdout:
                try:
                    message = json.loads(line)
                    if isinstance(message, dict):
                        target = self.messages if "id" in message or message.get("_closed") else self.notifications
                        target.put(message)
                except json.JSONDecodeError:
                    continue
        finally:
            self.messages.put({"_closed": True})
            self.notifications.put({"_closed": True})

    def _read_errors(self) -> None:
        assert self.proc and self.proc.stderr
        for line in self.proc.stderr:
            line = line.strip()
            if line and not line.startswith("WARNING: proceeding"):
                self.errors.append(line)

    def send(self, message: dict[str, Any]) -> None:
        if not self.proc or self.proc.poll() is not None or not self.proc.stdin:
            raise RuntimeError("Codex app-server stopped")
        self.proc.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: Any = None, timeout: float = 15,
                cancel: threading.Event | None = None) -> dict[str, Any]:
        self.ids += 1
        request_id = self.ids
        message: dict[str, Any] = {"method": method, "id": request_id}
        if params is not None:
            message["params"] = params
        self.send(message)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{method} timed out")
            try:
                response = self.messages.get(timeout=min(0.25, remaining) if cancel else remaining)
            except queue.Empty:
                if cancel and cancel.is_set():
                    raise InterruptedError(f"{method} cancelled")
                continue
            if response.get("_closed"):
                detail = self.errors[-1] if self.errors else "Codex app-server closed"
                raise RuntimeError(detail)
            if response.get("id") != request_id:
                continue
            if "error" in response:
                error = response.get("error") or {}
                raise RuntimeError(str(error.get("message") or error))
            result = response.get("result")
            return result if isinstance(result, dict) else {}

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if not proc:
            return
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass


def duration_label(minutes: Any, fallback: str) -> str:
    value = as_number(minutes)
    if value is None:
        return fallback
    rounded = int(value)
    if rounded == 300:
        return "5 hour"
    if rounded == 10080:
        return "7 day"
    if rounded % 1440 == 0:
        return f"{rounded // 1440} day"
    if rounded % 60 == 0:
        return f"{rounded // 60} hour"
    return f"{rounded} min"


def merge_dict(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge sparse app-server updates; null never clears known metadata."""
    merged = dict(base)
    for key, value in update.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def merge_codex_rate_update(result: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = dict(result)
    by_id = merged.get("rateLimitsByLimitId")
    buckets = dict(by_id) if isinstance(by_id, dict) else {}
    limit_id = str(update.get("limitId") or "codex")
    previous = buckets.get(limit_id) if isinstance(buckets.get(limit_id), dict) else {}
    buckets[limit_id] = merge_dict(previous, update)
    merged["rateLimitsByLimitId"] = buckets
    if limit_id == "codex" or not isinstance(merged.get("rateLimits"), dict):
        merged["rateLimits"] = merge_dict(
            merged.get("rateLimits") if isinstance(merged.get("rateLimits"), dict) else {}, update
        )
    return merged


def parse_codex_usage(result: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {}
    if result.get("_normalized"):
        return {key: value for key, value in result.items() if key != "_normalized"}
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    daily = result.get("dailyUsageBuckets") if isinstance(result.get("dailyUsageBuckets"), list) else []
    clean_daily = [
        {"date": str(item.get("startDate")), "tokens": int(as_number(item.get("tokens")) or 0)}
        for item in daily if isinstance(item, dict) and item.get("startDate")
    ]
    clean_daily.sort(key=lambda item: item["date"])
    return {
        "lifetime_tokens": as_number(summary.get("lifetimeTokens")),
        "current_streak_days": as_number(summary.get("currentStreakDays")),
        "longest_streak_days": as_number(summary.get("longestStreakDays")),
        "peak_daily_tokens": as_number(summary.get("peakDailyTokens")),
        "longest_turn_seconds": as_number(summary.get("longestRunningTurnSec")),
        "today_tokens": clean_daily[-1]["tokens"] if clean_daily else None,
        "last_7d_tokens": sum(item["tokens"] for item in clean_daily[-7:]),
        "daily_spark": sparkline([float(item["tokens"]) for item in clean_daily[-14:]], 14),
        "daily": clean_daily[-31:],
        "source": "account",
    }


def _last_codex_token_event(path: pathlib.Path) -> tuple[str, dict[str, float]] | None:
    """Read only the tail of a transcript and return its final cumulative token event."""
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - 8 * 1024 * 1024))
            chunk = handle.read()
    except OSError:
        return None
    for raw in reversed(chunk.splitlines()):
        if b'"token_count"' not in raw:
            continue
        try:
            event = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
        total = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else {}
        if payload.get("type") != "token_count" or not total:
            continue
        values = {
            key: as_number(total.get(key)) or 0
            for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens", "total_tokens")
        }
        return str(event.get("timestamp") or ""), values
    return None


def read_codex_local_usage(days: int = 31, now: dt.datetime | None = None) -> dict[str, Any]:
    now = now or dt.datetime.now(dt.timezone.utc)
    daily: dict[str, dict[str, float]] = {}
    sessions = 0
    for offset in range(days):
        day = (now - dt.timedelta(days=offset)).date()
        directory = CODEX_SESSIONS / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
        if not directory.is_dir():
            continue
        for path in directory.glob("*.jsonl"):
            found = _last_codex_token_event(path)
            if not found:
                continue
            timestamp, tokens = found
            try:
                event_day = dt.datetime.fromisoformat(timestamp.replace("Z", "+00:00")).date().isoformat()
            except ValueError:
                event_day = day.isoformat()
            bucket = daily.setdefault(event_day, {
                "tokens": 0, "input": 0, "cached": 0, "output": 0, "reasoning": 0, "sessions": 0,
            })
            bucket["tokens"] += tokens["total_tokens"]
            bucket["input"] += tokens["input_tokens"]
            bucket["cached"] += tokens["cached_input_tokens"]
            bucket["output"] += tokens["output_tokens"]
            bucket["reasoning"] += tokens["reasoning_output_tokens"]
            bucket["sessions"] += 1
            sessions += 1

    ordered = [{"date": key, **value} for key, value in sorted(daily.items())]
    today = now.date().isoformat()
    today_tokens = int(daily.get(today, {}).get("tokens", 0))
    last_7d_cutoff = (now.date() - dt.timedelta(days=6)).isoformat()
    last_7d = int(sum(item["tokens"] for item in ordered if item["date"] >= last_7d_cutoff))
    totals = {
        key: int(sum(item[key] for item in ordered))
        for key in ("tokens", "input", "cached", "output", "reasoning")
    }
    streak = longest = running = 0
    active_days = {item["date"] for item in ordered if item["tokens"] > 0}
    for offset in range(days):
        key = (now.date() - dt.timedelta(days=offset)).isoformat()
        if key in active_days:
            streak += 1
        else:
            break
    previous: dt.date | None = None
    for key in sorted(active_days):
        current = dt.date.fromisoformat(key)
        running = running + 1 if previous and current == previous + dt.timedelta(days=1) else 1
        longest = max(longest, running)
        previous = current
    return {
        "_normalized": True,
        "source": "local sessions",
        "scope_days": days,
        "today_tokens": today_tokens,
        "last_7d_tokens": last_7d,
        "period_tokens": totals["tokens"],
        "input_tokens": totals["input"],
        "cached_input_tokens": totals["cached"],
        "output_tokens": totals["output"],
        "reasoning_tokens": totals["reasoning"],
        "session_count": sessions,
        "current_streak_days": streak,
        "longest_streak_days": longest,
        "peak_daily_tokens": max((item["tokens"] for item in ordered), default=0),
        "daily_spark": sparkline([float(item["tokens"]) for item in ordered[-14:]], 14),
        "daily": ordered,
    }


def parse_codex_limits(result: dict[str, Any], usage: dict[str, Any] | None = None) -> Snapshot:
    by_id = result.get("rateLimitsByLimitId")
    buckets: list[tuple[str, dict[str, Any]]] = []
    if isinstance(by_id, dict):
        buckets = [(str(key), value) for key, value in by_id.items() if isinstance(value, dict)]
        buckets.sort(key=lambda pair: pair[0] != "codex")
    if not buckets:
        candidate = result.get("rateLimits")
        if isinstance(candidate, dict):
            buckets = [(str(candidate.get("limitId") or "codex"), candidate)]

    windows: list[Window] = []
    bucket_details: list[dict[str, Any]] = []
    for index, (limit_id, bucket) in enumerate(buckets):
        group = str(bucket.get("limitName") or limit_id)
        item_windows = []
        for key, fallback in (("primary", "Primary"), ("secondary", "Secondary")):
            item = bucket.get(key)
            if not isinstance(item, dict):
                continue
            used = clamp_percent(item.get("usedPercent"))
            if used is None:
                continue
            label = duration_label(item.get("windowDurationMins"), fallback)
            window = Window(label, used, as_number(item.get("resetsAt")), group)
            # Only the plan-level bucket (sorted first) is displayed, so the
            # panel reads like Claude's 5h/7d view; per-model buckets remain
            # available under extras["buckets"].
            if index == 0:
                windows.append(window)
            item_windows.append(dataclasses.asdict(window))
        bucket_details.append({"limit_id": limit_id, "name": group, "windows": item_windows})

    bucket = buckets[0][1] if buckets else {}
    plan = str(bucket.get("planType") or "Codex plan").replace("_", " ").title()
    extras: dict[str, Any] = {"descriptor_label": "plan", "buckets": bucket_details}
    credits = next((value.get("credits") for _, value in buckets
                    if isinstance(value.get("credits"), dict)), None)
    if isinstance(credits, dict):
        extras["credits"] = {
            "balance": credits.get("balance"),
            "has_credits": bool(credits.get("hasCredits")),
            "unlimited": bool(credits.get("unlimited")),
        }
    reset_credits = result.get("rateLimitResetCredits")
    if isinstance(reset_credits, dict):
        extras["reset_passes"] = reset_credits.get("availableCount")
    individual = bucket.get("individualLimit")
    if isinstance(individual, dict):
        extras["spend_limit"] = {
            "limit": individual.get("limit"),
            "used": individual.get("used"),
            "remaining_percent": as_number(individual.get("remainingPercent")),
            "resets_at": as_number(individual.get("resetsAt")),
        }
    reached = next((value.get("rateLimitReachedType") for _, value in buckets
                    if value.get("rateLimitReachedType")), None)
    if reached:
        extras["limit_reached_type"] = reached
    parsed_usage = parse_codex_usage(usage)
    if parsed_usage:
        extras["usage"] = parsed_usage
    if not windows:
        return Snapshot("Codex", "waiting", plan, [], "No plan rate-limit windows returned", time.time(), extras=extras)
    status = "limited" if reached else "ready"
    return Snapshot("Codex", status, plan, windows, "Live from Codex app-server", time.time(), extras=extras)


class CodexWorker(threading.Thread):
    def __init__(self, store: Store, stop: threading.Event, refresh: threading.Event,
                 paused: threading.Event, interval: float, history: HistoryStore,
                 token_history: TokenHistoryStore) -> None:
        super().__init__(name="codex-usage", daemon=True)
        self.store = store
        self.stop = stop
        self.refresh = refresh
        self.paused = paused
        self.interval = max(5.0, interval)
        self.history = history
        self.token_history = token_history
        self.server: AppServer | None = None
        self.rate_result: dict[str, Any] = {}
        self.usage_result: dict[str, Any] | None = None
        self.usage_error: str | None = None
        self.usage_pending = False
        self.next_usage_read = 0.0
        self.next_token_scan = 0.0

    def run(self) -> None:
        failures = 0
        try:
            while not self.stop.is_set():
                try:
                    while self.paused.is_set() and not self.stop.is_set():
                        self.stop.wait(0.25)
                    if self.stop.is_set():
                        break
                    if self.server is None:
                        self.server = AppServer()
                        self.server.start()
                    self.rate_result = self.server.request("account/rateLimits/read", timeout=15, cancel=self.stop)
                    usage_due = time.monotonic() >= self.next_usage_read
                    self.usage_pending = usage_due
                    if usage_due:
                        self.next_usage_read = time.monotonic() + 300
                        try:
                            self.usage_result = read_codex_local_usage()
                            self.usage_error = None
                        except Exception as exc:
                            self.usage_error = str(exc)
                        finally:
                            self.usage_pending = False
                    self.token_history.ingest_codex()
                    self.next_token_scan = time.monotonic() + 2
                    self._publish("Live from Codex app-server")
                    failures = 0
                    self.refresh.clear()
                    self._wait(self.interval)
                except Exception as exc:  # app-server/auth failures are presented, then retried
                    failures += 1
                    if self.server:
                        self.server.close()
                        self.server = None
                    delay = min(60.0, 5.0 * (2 ** min(failures - 1, 3)))
                    self.store.set(Snapshot(
                        "Codex", "error", "Codex plan", [], str(exc), time.time(), time.time() + delay
                    ))
                    self._wait(delay)
        finally:
            if self.server:
                self.server.close()

    def _publish(self, detail: str) -> None:
        snapshot = parse_codex_limits(self.rate_result, self.usage_result)
        snapshot.detail = detail
        snapshot.next_refresh_at = time.time() + self.interval
        if self.usage_error:
            snapshot.extras["usage_error"] = self.usage_error
        snapshot.extras["usage_pending"] = self.usage_pending
        self.store.set(self.history.enrich(snapshot))

    def force_close(self) -> None:
        if self.server:
            self.server.close()

    def _wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while not self.stop.is_set() and not self.refresh.is_set():
            timeout = min(0.25, max(0.0, deadline - time.monotonic()))
            if timeout <= 0:
                break
            try:
                notification = self.server.notifications.get(timeout=timeout) if self.server else {}
            except queue.Empty:
                notification = {}
            if notification.get("_closed"):
                raise RuntimeError("Codex app-server closed")
            if notification.get("method") == "account/rateLimits/updated":
                params = notification.get("params")
                update = params.get("rateLimits") if isinstance(params, dict) else None
                if isinstance(update, dict):
                    self.rate_result = merge_codex_rate_update(self.rate_result, update)
                    self._publish("Push update from Codex app-server")
            if time.monotonic() >= self.next_token_scan:
                self.token_history.ingest_codex()
                self.next_token_scan = time.monotonic() + 2
            if time.monotonic() >= deadline:
                break
        self.refresh.clear()


def _iso_timestamp(value: Any) -> float | None:
    try:
        return dt.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def read_grok_billing() -> dict[str, Any] | None:
    """Tail-read Grok's unified log for the newest plan billing snapshot."""
    try:
        with GROK_LOG.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - 4 * 1024 * 1024))
            chunk = handle.read()
    except OSError:
        return None
    for raw in reversed(chunk.splitlines()):
        if b"billing: fetched credits config" not in raw:
            continue
        try:
            entry = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        ctx = entry.get("ctx") if isinstance(entry.get("ctx"), dict) else {}
        config = ctx.get("config") if isinstance(ctx.get("config"), dict) else {}
        used = clamp_percent(config.get("creditUsagePercent"))
        if used is None:
            continue
        period = config.get("currentPeriod") if isinstance(config.get("currentPeriod"), dict) else {}

        def wallet(key: str) -> float | None:
            item = config.get(key)
            return as_number(item.get("val")) if isinstance(item, dict) else as_number(item)

        return {
            "used": used,
            "period_start": _iso_timestamp(period.get("start") or config.get("billingPeriodStart")),
            "resets_at": _iso_timestamp(period.get("end") or config.get("billingPeriodEnd")),
            "captured_at": _iso_timestamp(entry.get("ts")),
            "plan": str(ctx.get("subscriptionTier") or "Grok plan"),
            "on_demand_used": wallet("onDemandUsed"),
            "on_demand_cap": wallet("onDemandCap"),
            "prepaid_balance": wallet("prepaidBalance"),
        }
    return None


def parse_grok_snapshot(billing: dict[str, Any] | None, usage: dict[str, Any] | None) -> Snapshot:
    now = time.time()
    extras: dict[str, Any] = {"descriptor_label": "plan"}
    if usage:
        extras["usage"] = usage
    if not billing:
        installed = shutil.which("grok") or (GROK_HOME / "bin" / "grok").exists()
        detail = "Run one Grok session to seed plan usage" if installed else "Grok CLI not found"
        return Snapshot("Grok", "waiting", "Grok plan", [], detail, None, extras=extras)
    label = "period"
    if billing.get("resets_at") and billing.get("period_start"):
        label = duration_label((billing["resets_at"] - billing["period_start"]) / 60, label)
    windows = [Window(label, billing["used"], billing.get("resets_at"))]
    extras["billing"] = selected_fields(billing, ("on_demand_used", "on_demand_cap", "prepaid_balance"))
    captured = billing.get("captured_at")
    stale = captured is None or now - captured > 900
    detail = "Last Grok billing snapshot" if stale else "Live from Grok logs"
    return Snapshot("Grok", "stale" if stale else "ready", billing["plan"], windows, detail,
                    captured, extras=extras)


class GrokWorker(threading.Thread):
    def __init__(self, store: Store, stop: threading.Event, refresh: threading.Event,
                 paused: threading.Event, interval: float, history: HistoryStore,
                 token_history: TokenHistoryStore) -> None:
        super().__init__(name="grok-usage", daemon=True)
        self.store = store
        self.stop = stop
        self.refresh = refresh
        self.paused = paused
        self.interval = max(5.0, interval)
        self.history = history
        self.token_history = token_history
        self.usage: dict[str, Any] | None = None
        self.next_usage_read = 0.0

    def run(self) -> None:
        while not self.stop.is_set():
            if self.paused.is_set():
                self.stop.wait(0.25)
                continue
            try:
                if self.refresh.is_set():
                    self.next_usage_read = 0.0
                self.token_history.ingest_grok()
                if time.monotonic() >= self.next_usage_read:
                    self.usage = self.token_history.daily_usage("Grok")
                    self.next_usage_read = time.monotonic() + 60
                snapshot = parse_grok_snapshot(read_grok_billing(), self.usage)
                snapshot.next_refresh_at = time.time() + self.interval
                self.store.set(self.history.enrich(snapshot))
            except Exception as exc:  # local reads are retried on the next tick
                self.store.set(Snapshot("Grok", "error", "Grok plan", [], str(exc), time.time()))
            self.refresh.clear()
            self._wait(self.interval)

    def _wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while (not self.stop.is_set() and not self.refresh.is_set()
               and time.monotonic() < deadline):
            self.stop.wait(0.25)


def http_json(url: str, headers: dict[str, str], timeout: float = 10) -> dict[str, Any]:
    """GET a JSON document. Keys arrive via headers and are never written to disk."""
    request = urllib.request.Request(url, headers={"User-Agent": f"ai-usage/{VERSION}", **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code} from {request.host}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"{request.host}: {error.reason}") from error
    return data if isinstance(data, dict) else {}


def poll_openrouter() -> Snapshot:
    key = provider_env(PROVIDERS["OpenRouter"])
    headers = {"Authorization": f"Bearer {key}"}
    credits = http_json("https://openrouter.ai/api/v1/credits", headers).get("data") or {}
    info = http_json("https://openrouter.ai/api/v1/key", headers).get("data") or {}
    total = as_number(credits.get("total_credits")) or 0
    used = as_number(credits.get("total_usage")) or 0
    windows = []
    if total > 0:
        windows.append(Window("credits", round(max(0.0, min(100.0, used / total * 100)), 1)))
    plan = "Free tier" if info.get("is_free_tier") else str(info.get("label") or "Credits")
    remaining = total - used
    balance_rows = [f"credits {money(remaining)} left of {money(total)} purchased"]
    limit = as_number(info.get("limit"))
    if limit is not None:
        balance_rows.append(
            f"key limit {money(limit)} · remaining {money(as_number(info.get('limit_remaining')) or 0)}")
    detail = f"{money(remaining)} credits left · Live from OpenRouter API"
    extras = {"descriptor_label": "key", "balance_rows": balance_rows}
    status = "limited" if total > 0 and remaining <= 0 else "ready"
    return Snapshot("OpenRouter", status, plan, windows, detail, time.time(), extras=extras)


def _zai_quota_items(value: Any, found: list[dict[str, Any]]) -> None:
    if isinstance(value, dict):
        keys = {key.lower() for key in value}
        if (any("percent" in key for key in keys) or
                ({"usage", "limit"} <= keys) or ({"used", "total"} <= keys)):
            found.append(value)
        for child in value.values():
            _zai_quota_items(child, found)
    elif isinstance(value, list):
        for child in value:
            _zai_quota_items(child, found)


def poll_zai() -> Snapshot:
    """Z.ai / Zhipu GLM Coding Plan quota. The endpoint is undocumented, so the
    response is parsed defensively: any object carrying a percentage (or a
    usage+limit pair) becomes a window."""
    key = provider_env(PROVIDERS["Z.ai"])
    headers = {"Authorization": str(key), "Accept-Language": "en-US,en"}
    last_error: Exception | None = None
    payload = None
    for url in ("https://api.z.ai/api/monitor/usage/quota/limit",
                "https://open.bigmodel.cn/api/monitor/usage/quota/limit"):
        try:
            payload = http_json(url, headers)
            break
        except RuntimeError as error:
            last_error = error
    if payload is None:
        raise RuntimeError(str(last_error))

    def field(item: dict[str, Any], *names: str) -> Any:
        lowered = {key.lower(): value for key, value in item.items()}
        return next((lowered[name] for name in names if lowered.get(name) is not None), None)

    items: list[dict[str, Any]] = []
    _zai_quota_items(payload.get("data", payload), items)
    windows: list[Window] = []
    for item in items:
        percent = clamp_percent(field(item, "percent", "percentage", "usagepercent", "percentused"))
        if percent is None:
            usage = as_number(field(item, "usage", "used", "currentusage"))
            limit = as_number(field(item, "limit", "total", "quota"))
            if usage is not None and limit:
                percent = clamp_percent(usage / limit * 100)
        if percent is None:
            continue
        reset = as_number(field(item, "resettime", "refreshtime", "nextresettime", "nextrefreshtime"))
        if reset and reset > 4e12:  # epoch milliseconds
            reset /= 1000
        label = str(field(item, "name", "type", "cycle", "unit") or f"quota {len(windows) + 1}")
        windows.append(Window(label[:18], percent, reset))
    status = "ready" if windows else "waiting"
    detail = ("Live from Z.ai quota API" if windows else
              "Quota response had no recognizable windows")
    return Snapshot("Z.ai", status, "Coding Plan", windows[:6], detail, time.time(),
                    extras={"descriptor_label": "plan"})


def poll_deepseek() -> Snapshot:
    key = provider_env(PROVIDERS["DeepSeek"])
    data = http_json("https://api.deepseek.com/user/balance", {"Authorization": f"Bearer {key}"})
    infos = data.get("balance_infos") if isinstance(data.get("balance_infos"), list) else []
    balance_rows = []
    headline = None
    for info in infos:
        if not isinstance(info, dict):
            continue
        currency = str(info.get("currency") or "")
        total = as_number(info.get("total_balance"))
        if headline is None and total is not None:
            headline = f"{total:,.2f} {currency}".strip()
        balance_rows.append(
            f"balance {info.get('total_balance', '—')} {currency}"
            f" · granted {info.get('granted_balance', '—')}"
            f" · topped up {info.get('topped_up_balance', '—')}")
    available = data.get("is_available")
    status = "ready" if available or infos else "limited"
    detail = (f"balance {headline} · Live from DeepSeek API" if headline
              else "No balance returned · account unavailable")
    return Snapshot("DeepSeek", status, "API", [], detail, time.time(),
                    extras={"descriptor_label": "billing", "balance_rows": balance_rows})


def poll_kimi() -> Snapshot:
    key = provider_env(PROVIDERS["Kimi"])
    base = os.environ.get("MOONSHOT_BASE_URL", "https://api.moonshot.ai").rstrip("/")
    data = http_json(f"{base}/v1/users/me/balance", {"Authorization": f"Bearer {key}"})
    balance = data.get("data") if isinstance(data.get("data"), dict) else {}
    available = as_number(balance.get("available_balance"))
    balance_rows = [
        f"available {balance.get('available_balance', '—')}"
        f" · voucher {balance.get('voucher_balance', '—')}"
        f" · cash {balance.get('cash_balance', '—')}"
    ]
    status = "limited" if available is not None and available <= 0 else \
        "ready" if available is not None else "waiting"
    detail = (f"balance {available:,.2f} · Live from Moonshot API" if available is not None
              else "No balance returned")
    return Snapshot("Kimi", status, "API", [], detail, time.time(),
                    extras={"descriptor_label": "billing", "balance_rows": balance_rows})


API_POLLS = {"OpenRouter": poll_openrouter, "Z.ai": poll_zai,
             "DeepSeek": poll_deepseek, "Kimi": poll_kimi}


class ApiWorker(threading.Thread):
    """Polls one API-key provider's usage/balance endpoint."""

    def __init__(self, provider: str, poll: Any, store: Store, stop: threading.Event,
                 refresh: threading.Event, paused: threading.Event, interval: float,
                 history: HistoryStore) -> None:
        super().__init__(name=f"{PROVIDERS[provider].slug}-usage", daemon=True)
        self.provider = provider
        self.poll = poll
        self.store = store
        self.stop = stop
        self.refresh = refresh
        self.paused = paused
        self.interval = max(30.0, interval * 4)  # remote endpoints: poll gently
        self.history = history

    def run(self) -> None:
        while not self.stop.is_set():
            if self.paused.is_set():
                self.stop.wait(0.25)
                continue
            try:
                snapshot = self.poll()
                snapshot.next_refresh_at = time.time() + self.interval
                self.store.set(self.history.enrich(snapshot))
            except Exception as exc:  # network errors are shown, then retried
                self.store.set(Snapshot(self.provider, "error", "API", [], str(exc), time.time()))
            self.refresh.clear()
            self._wait(self.interval)

    def _wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while (not self.stop.is_set() and not self.refresh.is_set()
               and time.monotonic() < deadline):
            self.stop.wait(0.25)


class ChatSessionsWorker(threading.Thread):
    """Local collector for Gemini-CLI-family tools (Gemini CLI, Qwen Code)."""

    def __init__(self, provider: str, root: pathlib.Path, store: Store, stop: threading.Event,
                 refresh: threading.Event, paused: threading.Event, interval: float,
                 history: HistoryStore, token_history: TokenHistoryStore) -> None:
        super().__init__(name=f"{PROVIDERS[provider].slug}-usage", daemon=True)
        self.provider = provider
        self.root = root
        self.store = store
        self.stop = stop
        self.refresh = refresh
        self.paused = paused
        self.interval = max(5.0, interval)
        self.history = history
        self.token_history = token_history
        self.usage: dict[str, Any] | None = None
        self.next_usage_read = 0.0

    def run(self) -> None:
        while not self.stop.is_set():
            if self.paused.is_set():
                self.stop.wait(0.25)
                continue
            try:
                if self.refresh.is_set():
                    self.next_usage_read = 0.0
                self.token_history.ingest_chat_sessions(self.provider, self.root)
                if time.monotonic() >= self.next_usage_read:
                    self.usage = self.token_history.daily_usage(self.provider)
                    self.next_usage_read = time.monotonic() + 60
                usage = self.usage or {}
                active = bool(usage.get("daily"))
                status = "ready"
                if active:
                    detail = (f"today {short_number(usage.get('today_tokens'))}"
                              f" · 7d {short_number(usage.get('last_7d_tokens'))} tokens"
                              f" · local transcripts")
                elif self.token_history._all_events(self.provider):
                    status = "stale"
                    detail = f"No {self.provider} activity in the last {usage.get('scope_days', 31)}d"
                else:
                    status = "waiting"
                    detail = f"No local {self.provider} sessions found yet"
                snapshot = Snapshot(self.provider, status, "local sessions", [], detail,
                                    time.time(), extras={"descriptor_label": "via",
                                                         **({"usage": usage} if active else {})})
                snapshot.next_refresh_at = time.time() + self.interval
                self.store.set(self.history.enrich(snapshot))
            except Exception as exc:  # local reads are retried on the next tick
                self.store.set(Snapshot(self.provider, "error", "local sessions", [],
                                        str(exc), time.time()))
            self.refresh.clear()
            self._wait(self.interval)

    def _wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while (not self.stop.is_set() and not self.refresh.is_set()
               and time.monotonic() < deadline):
            self.stop.wait(0.25)


class Palette:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.reset = "\033[0m" if enabled else ""
        self.dim = "\033[2m" if enabled else ""
        self.bold = "\033[1m" if enabled else ""
        self.cyan = "\033[38;5;81m" if enabled else ""
        self.purple = "\033[38;5;141m" if enabled else ""
        self.green = "\033[38;5;84m" if enabled else ""
        self.yellow = "\033[38;5;220m" if enabled else ""
        self.red = "\033[38;5;203m" if enabled else ""
        self.gray = "\033[38;5;245m" if enabled else ""

    def usage(self, value: float) -> str:
        return self.red if value >= 90 else self.yellow if value >= 70 else self.green


def visible_len(text: str) -> int:
    # Dashboard color codes are CSI SGR sequences only.
    import re
    return len(re.sub(r"\x1b\[[0-9;]*m", "", text))


def truncate_visible(text: str, width: int) -> str:
    import re
    output: list[str] = []
    visible = 0
    index = 0
    while index < len(text) and visible < width:
        match = re.match(r"\x1b\[[0-9;]*m", text[index:])
        if match:
            output.append(match.group(0))
            index += len(match.group(0))
            continue
        output.append(text[index])
        index += 1
        visible += 1
    if index < len(text) and any(part.startswith("\033[") for part in output):
        output.append("\033[0m")
    return "".join(output)


def pad(text: str, width: int) -> str:
    text = truncate_visible(text, width)
    return text + " " * max(0, width - visible_len(text))


def age_text(timestamp: float | None, now: float) -> str:
    if not timestamp:
        return "never"
    seconds = max(0, int(now - timestamp))
    if seconds < 5:
        return "now"
    if seconds < 60:
        return f"{seconds}s ago"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    return f"{seconds // 3600}h ago"


def countdown(timestamp: float | None, now: float) -> str:
    if not timestamp:
        return "reset unknown"
    remaining = int(timestamp - now)
    if remaining <= 0:
        return "resetting…"
    days, remaining = divmod(remaining, 86400)
    hours, remaining = divmod(remaining, 3600)
    minutes = remaining // 60
    if days:
        return f"resets in {days}d {hours}h"
    if hours:
        return f"resets in {hours}h {minutes}m"
    return f"resets in {max(1, minutes)}m"


def reset_text(timestamp: float | None, now: float) -> str:
    relative = countdown(timestamp, now)
    if not timestamp:
        return relative
    local = dt.datetime.fromtimestamp(timestamp).astimezone().strftime("%a %I:%M %p").replace(" 0", " ")
    return f"{relative} · {local}"


def short_number(value: Any) -> str:
    number = as_number(value)
    if number is None:
        return "—"
    for threshold, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if abs(number) >= threshold:
            return f"{number / threshold:.1f}{suffix}"
    return f"{number:.0f}"


def short_duration(seconds: Any) -> str:
    value = as_number(seconds)
    if value is None:
        return "—"
    if value >= 86400:
        return f"{value / 86400:.1f}d"
    if value >= 3600:
        return f"{value / 3600:.1f}h"
    if value >= 60:
        return f"{value / 60:.0f}m"
    return f"{value:.0f}s"


def progress_bar(used: float, width: int, palette: Palette) -> str:
    width = max(8, width)
    filled = max(0, min(width, round(width * used / 100)))
    return f"{palette.usage(used)}{'━' * filled}{palette.gray}{'─' * (width - filled)}{palette.reset}"


def window_trend(snapshot: Snapshot, window: Window) -> dict[str, Any]:
    trends = snapshot.extras.get("trends")
    if not isinstance(trends, dict):
        return {}
    value = trends.get(f"{window.group}|{window.label}")
    return value if isinstance(value, dict) else {}


def pace_advisory(window: Window, trend: dict[str, Any], warn: float, critical: float,
                  now: float) -> list[str]:
    """Translate already-computed burn/safe pace into ETA-to-threshold + headroom lines."""
    burn = as_number(trend.get("burn_per_hour"))
    safe = as_number(trend.get("safe_per_hour"))
    lines: list[str] = []
    if burn and burn > 0:
        crossings = []
        for threshold in sorted({warn, critical}):
            if window.used < threshold:
                eta = now + (threshold - window.used) / burn * 3600
                if window.resets_at is None or eta < window.resets_at:
                    crossings.append(f"{threshold:.0f}% in ~{short_duration(eta - now)}")
        if crossings:
            lines.append("→ " + " · ".join(crossings))
    if safe is not None and burn and burn > 0:
        headroom = round(safe - burn, 1)
        if headroom >= 0:
            lines.append(f"safe pace: ~{safe:.1f}%/h leaves {headroom:.1f}%/h headroom")
        else:
            lines.append(f"over safe pace: ~{burn:.1f}%/h vs {safe:.1f}%/h budget")
    return lines


def alert_level(snapshot: Snapshot, warn: float, critical: float) -> int:
    level = 0
    for window in snapshot.windows:
        level = max(level, 2 if window.used >= critical else 1 if window.used >= warn else 0)
        trend = window_trend(snapshot, window)
        forecast = as_number(trend.get("projected_exhaustion_at"))
        if forecast and window.resets_at and forecast < window.resets_at:
            level = max(level, 1)
    if snapshot.extras.get("limit_reached_type"):
        level = 2
    return level


def crossing_message(data: dict[str, Snapshot], providers: tuple[str, ...],
                     warn: float, critical: float) -> tuple[int, str | None]:
    """Pure: highest alert level across providers and a one-line reason for it (or None)."""
    best_level = 0
    best_message: str | None = None
    for name in providers:
        snapshot = data.get(name)
        if snapshot is None:
            continue
        level = alert_level(snapshot, warn, critical)
        if level <= best_level:
            continue
        name_for_level = "critical" if level >= 2 else "warning"
        worst = max(snapshot.windows, key=lambda window: window.used, default=None)
        if worst is not None:
            best_message = f"{name} {worst.label} at {worst.used:.0f}% ({name_for_level})"
        elif snapshot.extras.get("limit_reached_type"):
            best_message = f"{name} rate limit reached ({name_for_level})"
        else:
            best_message = f"{name} ({name_for_level})"
        best_level = level
    return best_level, best_message


def local_usage_rows(usage: Any) -> list[str]:
    """Shared daily-ledger rows for providers tracked from local session files."""
    if not isinstance(usage, dict) or not usage.get("daily"):
        return []
    return [
        f"local tokens today {short_number(usage.get('today_tokens'))}"
        f" · 7d {short_number(usage.get('last_7d_tokens'))}"
        f" · {usage.get('scope_days', 31)}d {short_number(usage.get('period_tokens'))}"
        f" · daily {usage.get('daily_spark') or '—'}",
        f"turns {short_number(usage.get('turn_count'))}"
        f" · sessions {short_number(usage.get('session_count'))}"
        f" · streak {short_number(usage.get('current_streak_days'))}d"
        f"/{short_number(usage.get('longest_streak_days'))}d best"
        f" · peak {short_number(usage.get('peak_daily_tokens'))}",
    ]


def detail_rows(snapshot: Snapshot, now: float) -> list[str]:
    rows: list[str] = []
    if snapshot.provider == "Claude":
        context = snapshot.extras.get("context")
        if isinstance(context, dict):
            current = context.get("current_usage") if isinstance(context.get("current_usage"), dict) else {}
            used = clamp_percent(context.get("used_percentage"))
            size = as_number(context.get("context_window_size"))
            total_in = as_number(context.get("total_input_tokens"))
            ctx = f"context {used:.1f}%" if used is not None else "context —"
            if total_in is not None and size:
                ctx += f" · {short_number(total_in)}/{short_number(size)}"
            if current:
                ctx += (f" · in {short_number(current.get('input_tokens'))}"
                        f" · out {short_number(current.get('output_tokens'))}"
                        f" · cache {short_number((as_number(current.get('cache_creation_input_tokens')) or 0) + (as_number(current.get('cache_read_input_tokens')) or 0))}")
            rows.append(ctx)
        cost = snapshot.extras.get("cost")
        if isinstance(cost, dict) and cost:
            value = as_number(cost.get("total_cost_usd"))
            rows.append(
                f"session cost {f'${value:.2f}' if value is not None else '—'}"
                f" · elapsed {short_duration((as_number(cost.get('total_duration_ms')) or 0) / 1000)}"
                f" · API {short_duration((as_number(cost.get('total_api_duration_ms')) or 0) / 1000)}"
                f" · lines +{short_number(cost.get('total_lines_added'))}/-{short_number(cost.get('total_lines_removed'))}"
            )
        session = snapshot.extras.get("session")
        mode = snapshot.extras.get("mode")
        pieces = []
        if isinstance(session, dict):
            pieces.extend(str(session[key]) for key in ("name", "project", "repo") if session.get(key))
        if isinstance(mode, dict):
            if mode.get("effort"):
                pieces.append(f"effort {mode['effort']}")
            if "thinking" in mode:
                pieces.append(f"thinking {'on' if mode['thinking'] else 'off'}")
        active = snapshot.extras.get("active_sessions")
        if active:
            pieces.append(f"{active} active session{'s' if active != 1 else ''}")
        if pieces:
            rows.append(" · ".join(pieces))
        if snapshot.extras.get("rejected_replays"):
            rows.append(f"rejected stale replays {snapshot.extras['rejected_replays']}")
    elif snapshot.provider == "Grok":
        billing = snapshot.extras.get("billing")
        if isinstance(billing, dict):
            pieces = []
            if as_number(billing.get("on_demand_cap")):
                pieces.append(f"on-demand {money(billing.get('on_demand_used'))}"
                              f"/{money(billing.get('on_demand_cap'))}")
            if as_number(billing.get("prepaid_balance")):
                pieces.append(f"prepaid {money(billing.get('prepaid_balance'))}")
            if pieces:
                rows.append(" · ".join(pieces))
        rows.extend(local_usage_rows(snapshot.extras.get("usage")))
    elif snapshot.provider == "Codex":
        credits = snapshot.extras.get("credits")
        pieces = []
        if isinstance(credits, dict):
            credit_text = "unlimited" if credits.get("unlimited") else str(credits.get("balance") or "0")
            pieces.append(f"credits {credit_text}")
            pieces.append("credit access" if credits.get("has_credits") else "no credit access")
        if "reset_passes" in snapshot.extras:
            pieces.append(f"reset passes {snapshot.extras['reset_passes']}")
        if pieces:
            rows.append(" · ".join(pieces))
        spend = snapshot.extras.get("spend_limit")
        if isinstance(spend, dict):
            rows.append(
                f"spend {spend.get('used', '—')}/{spend.get('limit', '—')}"
                f" · {short_number(spend.get('remaining_percent'))}% left"
                f" · {reset_text(as_number(spend.get('resets_at')), now)}"
            )
        usage = snapshot.extras.get("usage")
        if isinstance(usage, dict):
            if usage.get("source") == "local sessions":
                rows.append(
                    f"local tokens today {short_number(usage.get('today_tokens'))}"
                    f" · 7d {short_number(usage.get('last_7d_tokens'))}"
                    f" · {usage.get('scope_days', 31)}d {short_number(usage.get('period_tokens'))}"
                    f" · daily {usage.get('daily_spark') or '—'}"
                )
                rows.append(
                    f"input {short_number(usage.get('input_tokens'))}"
                    f" · cached {short_number(usage.get('cached_input_tokens'))}"
                    f" · output {short_number(usage.get('output_tokens'))}"
                    f" · reasoning {short_number(usage.get('reasoning_tokens'))}"
                    f" · sessions {short_number(usage.get('session_count'))}"
                )
            else:
                rows.append(
                    f"tokens today {short_number(usage.get('today_tokens'))}"
                    f" · 7d {short_number(usage.get('last_7d_tokens'))}"
                    f" · lifetime {short_number(usage.get('lifetime_tokens'))}"
                    f" · daily {usage.get('daily_spark') or '—'}"
                )
            rows.append(
                f"streak {short_number(usage.get('current_streak_days'))}d"
                f"/{short_number(usage.get('longest_streak_days'))}d best"
                f" · peak {short_number(usage.get('peak_daily_tokens'))}"
                + (f" · longest turn {short_duration(usage.get('longest_turn_seconds'))}"
                   if usage.get("longest_turn_seconds") is not None else "")
            )
        if snapshot.extras.get("limit_reached_type"):
            rows.append(f"limit state {str(snapshot.extras['limit_reached_type']).replace('_', ' ')}")
        if snapshot.extras.get("usage_pending"):
            rows.append("token activity loading…")
        elif snapshot.extras.get("usage_error"):
            rows.append(f"token activity unavailable · {snapshot.extras['usage_error']}")
    else:
        rows.extend(str(row) for row in snapshot.extras.get("balance_rows") or [])
        rows.extend(local_usage_rows(snapshot.extras.get("usage")))
    return rows


def _resample(values: list[float], width: int) -> list[float]:
    if len(values) <= width:
        return values
    result = []
    for index in range(width):
        start = int(index * len(values) / width)
        end = max(start + 1, int((index + 1) * len(values) / width))
        result.append(max(values[start:end]))
    return result


def short_money(value: Any) -> str:
    number = as_number(value) or 0
    if number >= 100:
        return f"${number:,.0f}"
    if number >= 1:
        return f"${number:.1f}"
    return f"${number:.2f}"


def token_chart_rows(summary: dict[str, Any], width: int, palette: Palette | None = None,
                     height: int = 4) -> list[str]:
    palette = palette or Palette(False)
    range_name = str(summary.get("range") or "1h")
    metric = str(summary.get("metric") or "rate")
    events = int(as_number(summary.get("events")) or 0)
    if not events:
        return [f"token graph {range_name} · waiting for the next completed response"]
    labels = {
        "rate": "tokens/min", "cumulative": "cumulative tokens",
        "context": "context %", "output": "output tokens/bucket",
        "cost": "est $ per bucket", "spend": "cumulative est $",
    }
    cost_usd = as_number(summary.get("cost_usd"))
    headline_total = (f"{money(cost_usd or 0)} est" if metric in ("cost", "spend")
                      else f"{short_number(summary.get('total_tokens'))} total")
    rows = [
        f"token graph {range_name} · {labels.get(metric, metric)} · {events} responses"
        f" · {summary.get('sessions', 0)} session{'s' if summary.get('sessions', 0) != 1 else ''}"
        f" · {headline_total}"
    ]
    plot_width = max(12, min(48, width - 11))
    values = _resample([as_number(value) or 0 for value in summary.get("values", [])], plot_width)
    peak = max(values, default=0)
    for row in range(height):
        threshold = peak * (height - row) / height if peak else 0
        if metric == "context":
            axis = f"{threshold:5.0f}%"
        elif metric in ("cost", "spend"):
            axis = f"{short_money(threshold):>6}"
        else:
            axis = f"{short_number(threshold):>6}"
        bars = "".join("█" if value >= threshold and value > 0 else " " for value in values)
        rows.append(f"{axis} ┤{palette.cyan}{bars}{palette.reset}")
    rows.append(f"       └{'─' * len(values)} now")
    breakdown = tuple(as_number(summary.get(key)) or 0 for key in
                      ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens"))
    # Grok events carry no input/output split; hide an all-zero breakdown.
    footer = ""
    if any(breakdown):
        footer = (
            f"input {short_number(breakdown[0])} · cached {short_number(breakdown[1])}"
            f" · output {short_number(breakdown[2])} · reasoning {short_number(breakdown[3])} · "
        )
    footer += f"avg {short_number(summary.get('average_tokens_per_minute'))}/min"
    cache_hit = as_number(summary.get("cache_hit_percent"))
    if cache_hit and (as_number(summary.get("input_tokens")) or as_number(summary.get("cached_tokens"))):
        footer += f" · cache hit {cache_hit:.0f}%"
    out_in = as_number(summary.get("output_per_input"))
    if out_in and as_number(summary.get("input_tokens")):
        footer += f" · out/in {out_in:.2f}"
    if cost_usd is not None and metric not in ("cost", "spend"):
        footer += f" · est {money(cost_usd)}"
    rows.append(footer)
    return rows


def panel(snapshot: Snapshot, width: int, now: float, palette: Palette, icon: str,
          details: bool, graph: bool, warn: float, critical: float) -> list[str]:
    inside = width - 2
    status_color = {
        "ready": palette.green,
        "stale": palette.yellow,
        "waiting": palette.yellow,
        "error": palette.red,
        "limited": palette.red,
    }.get(snapshot.status, palette.cyan)
    status_mark = "●" if snapshot.status == "ready" else "◐" if snapshot.status in {"waiting", "stale"} else "×"
    descriptor = snapshot.extras.get("descriptor_label", "plan")
    title = f" {icon} {palette.bold}{snapshot.provider}{palette.reset}  {palette.dim}{descriptor} {snapshot.plan}{palette.reset}"
    state = f"{status_color}{status_mark}{palette.reset} {age_text(snapshot.updated_at, now)} "
    gap = max(1, inside - visible_len(title) - visible_len(state))
    lines = [f"╭{'─' * inside}╮", f"│{pad(title + ' ' * gap + state, inside)}│"]
    if snapshot.windows:
        for window in snapshot.windows[:6]:
            label = f" {window.label[:18]:<18}"
            marker = "!" if window.used >= warn else " "
            percent = f"{marker}{window.used:5.1f}% "
            bar_width = max(8, inside - visible_len(label) - visible_len(percent) - 2)
            lines.append(f"│{pad(label + progress_bar(window.used, bar_width, palette) + ' ' + percent, inside)}│")
            trend = window_trend(snapshot, window)
            forecast = as_number(trend.get("projected_exhaustion_at"))
            risk = ""
            if forecast and window.resets_at and forecast < window.resets_at:
                risk = f" · {palette.yellow}pace exhausts {countdown(forecast, now).replace('resets ', '')}{palette.reset}"
            reset = f"   {100 - window.used:.1f}% left · {palette.dim}{reset_text(window.resets_at, now)}{palette.reset}{risk}"
            lines.append(f"│{pad(reset, inside)}│")
            advisory = pace_advisory(window, trend, warn, critical, now)
            if advisory and advisory[0].startswith("→"):
                eta_color = palette.red if window.used >= warn else palette.yellow
                lines.append(f"│{pad('   ' + eta_color + advisory[0] + palette.reset, inside)}│")
            if details and trend:
                burn = as_number(trend.get("burn_per_hour"))
                safe = as_number(trend.get("safe_per_hour"))
                trend_line = f"   24h {trend.get('spark_24h') or '—'} · 7d {trend.get('spark_7d') or '—'}"
                if burn is not None:
                    trend_line += f" · pace {burn:.1f}%/h"
                if safe is not None:
                    trend_line += f" · safe {safe:.1f}%/h"
                lines.append(f"│{pad(palette.dim + trend_line + palette.reset, inside)}│")
                for line in advisory:
                    if not line.startswith("→"):
                        lines.append(f"│{pad('   ' + palette.dim + line + palette.reset, inside)}│")
    else:
        lines.append(f"│{pad('  ' + status_color + snapshot.detail + palette.reset, inside)}│")
        lines.append(f"│{pad('', inside)}│")
    lines.append(f"│{pad('  ' + palette.dim + snapshot.detail + palette.reset, inside)}│")
    if graph:
        token_series = snapshot.extras.get("token_series")
        if isinstance(token_series, dict):
            for row in token_chart_rows(token_series, inside - 2, palette):
                lines.append(f"│{pad('  ' + row, inside)}│")
    if details:
        for row in detail_rows(snapshot, now):
            lines.append(f"│{pad('  ' + palette.dim + row + palette.reset, inside)}│")
    lines.append(f"╰{'─' * inside}╯")
    return lines


def compact_line(snapshot: Snapshot, width: int, now: float, palette: Palette,
                 warn: float, critical: float) -> str:
    level = alert_level(snapshot, warn, critical)
    mark = f"{palette.red}!!{palette.reset}" if level == 2 else f"{palette.yellow}!{palette.reset}" if level else "·"
    windows = "  ".join(
        f"{window.label} {palette.usage(window.used)}{window.used:.0f}%{palette.reset}"
        f"/{100 - window.used:.0f}% left {countdown(window.resets_at, now).replace('resets ', '')}"
        for window in snapshot.windows
    )
    body = windows or snapshot.detail
    return pad(f"{mark} {palette.bold}{snapshot.provider}{palette.reset} {palette.dim}{snapshot.plan}{palette.reset}  {body}", width)


def run_statusline(args: argparse.Namespace) -> int:
    """One-shot, side-effect-free status line read from on-disk caches only (no network, no workers)."""
    providers = provider_names(args.provider)
    palette = Palette(not args.no_color and "NO_COLOR" not in os.environ)
    token_store = TokenHistoryStore()
    segments: list[str] = []
    for name in providers:
        spec = PROVIDERS[name]
        icon = f"{getattr(palette, spec.color, palette.cyan)}{spec.icon}{palette.reset}"
        if name == "Claude":
            claude = parse_claude_cache(read_json(CLAUDE_CACHE), "unknown")
            pieces = [
                f"{window.label.replace('5 hour', '5h').replace('7 day', '7d')} "
                f"{palette.usage(window.used)}{window.used:.0f}%{palette.reset}"
                for window in claude.windows
            ]
            segments.append(f"{icon} " + (" · ".join(pieces) if pieces else "—"))
        elif name == "Codex":
            today = as_number((read_codex_local_usage() or {}).get("today_tokens"))
            segments.append(f"{icon} today {short_number(today)}" if today is not None else f"{icon} —")
        elif name in EVENT_PROVIDERS:
            usage = token_store.daily_usage(name, days=8)
            segments.append(f"{icon} today {short_number(usage.get('today_tokens'))}")
        # API-key providers are skipped: the status line never touches the network.
    print("  ".join(segments))
    return 0


def money(value: Any) -> str:
    number = as_number(value) or 0
    return f"${number:,.2f}"


def usage_total_rows(summary: dict[str, Any], palette: Palette | None = None) -> list[str]:
    palette = palette or Palette(False)
    day = summary.get("24h") if isinstance(summary.get("24h"), dict) else {}
    total = summary.get("total") if isinstance(summary.get("total"), dict) else {}
    rows = [
        f"{palette.bold}ESTIMATED API-EQUIVALENT{palette.reset}"
        f"  {palette.dim}(subscription usage; not an invoice){palette.reset}",
        f"24h       {palette.green}{money(day.get('cost'))}{palette.reset}"
        f"   {short_number(day.get('tokens'))} tokens",
        f"Tracked   {palette.cyan}{money(total.get('cost'))}{palette.reset}"
        f"   {short_number(total.get('tokens'))} tokens",
    ]
    # Grok events carry no input/output split; hide an all-zero breakdown.
    if any(as_number(total.get(key)) for key in ("input", "cached", "output", "reasoning")):
        rows.append(
            f"{palette.dim}Input {short_number(total.get('input'))} · Cached {short_number(total.get('cached'))}"
            f" · Output {short_number(total.get('output'))} · Reasoning {short_number(total.get('reasoning'))}{palette.reset}"
        )
    return rows


def render(data: dict[str, Snapshot], paused: bool, help_open: bool, palette: Palette,
           details: bool, compact: bool, graph: bool, providers: tuple[str, ...],
           warn: float, critical: float) -> str:
    now = time.time()
    columns = shutil.get_terminal_size((88, 28)).columns
    width = max(48, min(94, columns - 2))
    spin = SPINNERS[int(time.monotonic() * 8) % len(SPINNERS)]
    pulse = f"{palette.yellow}⚡{palette.reset}"
    levels = [alert_level(data[name], warn, critical) for name in providers]
    alert_count = sum(level > 0 for level in levels)
    alert_text = f"  {palette.red if 2 in levels else palette.yellow}! {alert_count} alert{'s' if alert_count != 1 else ''}{palette.reset}" if alert_count else ""
    title = f"{pulse}  {palette.bold}AI POWER GRID{palette.reset}  {palette.dim}// plan telemetry{palette.reset}{alert_text}"
    mode = f"{palette.yellow}⏸ paused{palette.reset}" if paused else f"{palette.cyan}{spin} live{palette.reset}"
    header_gap = max(1, width - visible_len(title) - visible_len(mode))
    lines = [pad(title + " " * header_gap + mode, width), ""]
    summary = data[providers[0]].extras.get("usage_totals") if providers else None
    if isinstance(summary, dict):
        lines.extend(pad(row, width) for row in usage_total_rows(summary, palette))
        lines.append("")
    icons = {name: spec.icon for name, spec in PROVIDERS.items()}
    if compact:
        lines.extend(compact_line(data[name], width, now, palette, warn, critical) for name in providers)
    else:
        for index, name in enumerate(providers):
            if index:
                lines.append("")
            lines.extend(panel(data[name], width, now, palette, icons.get(name, "◇"), details, graph, warn, critical))
    lines.append("")
    if help_open:
        lines.append(f"{palette.bold}keys{palette.reset}  q quit · r refresh · d details · g graph · t metric · 1-4 range · c compact · h close")
        lines.append(f"{palette.dim}Local CLIs are read from their session files; API providers poll with your env keys. No secrets are cached.{palette.reset}")
    else:
        motto = MOTTOS[int(time.monotonic() // 12) % len(MOTTOS)]
        controls = "q quit · d details · g graph · t metric · 1-4 range · h help"
        gap = max(2, width - len(motto) - len(controls))
        lines.append(pad(f"{palette.dim}{motto}{palette.reset}" + " " * gap + f"{palette.gray}{controls}{palette.reset}", width))
    return "\n".join(lines)


def snapshot_dict(snapshot: Snapshot) -> dict[str, Any]:
    return {
        "provider": snapshot.provider,
        "status": snapshot.status,
        "plan": snapshot.plan,
        "windows": [dataclasses.asdict(window) for window in snapshot.windows],
        "detail": snapshot.detail,
        "updated_at": snapshot.updated_at,
        "next_refresh_at": snapshot.next_refresh_at,
        "extras": snapshot.extras,
    }


def plain_output(data: dict[str, Snapshot], providers: tuple[str, ...], details: bool,
                 compact: bool, graph: bool, warn: float, critical: float) -> str:
    lines = ["AI plan usage"]
    now = time.time()
    summary = data[providers[0]].extras.get("usage_totals") if providers else None
    if isinstance(summary, dict):
        lines.extend(usage_total_rows(summary))
    for name in providers:
        item = data[name]
        if compact:
            windows = " · ".join(
                f"{window.label} {window.used:.1f}%/{100 - window.used:.1f}% left {countdown(window.resets_at, now)}"
                for window in item.windows
            )
            lines.append(f"{name} {item.plan}: {windows or item.detail}")
            continue
        lines.append(f"\n{name} · {item.plan or item.status}")
        if item.windows:
            for window in item.windows:
                lines.append(
                    f"  {window.label}: {window.used:.1f}% used · {100 - window.used:.1f}% left"
                    f" · {reset_text(window.resets_at, now)}"
                )
                trend = window_trend(item, window)
                advisory = pace_advisory(window, trend, warn, critical, now)
                if advisory and advisory[0].startswith("→"):
                    lines.append(f"    {advisory[0]}")
                if details and trend:
                    trend_text = f"    24h {trend.get('spark_24h') or '—'} · 7d {trend.get('spark_7d') or '—'}"
                    burn = as_number(trend.get("burn_per_hour"))
                    safe = as_number(trend.get("safe_per_hour"))
                    if burn is not None:
                        trend_text += f" · pace {burn:.1f}%/h"
                    if safe is not None:
                        trend_text += f" · safe {safe:.1f}%/h"
                    lines.append(trend_text)
                    for line in advisory:
                        if not line.startswith("→"):
                            lines.append(f"    {line}")
        else:
            lines.append(f"  {item.detail}")
        if details:
            lines.extend(f"  {row}" for row in detail_rows(item, now))
        if graph and isinstance(item.extras.get("token_series"), dict):
            lines.extend(f"  {row}" for row in token_chart_rows(item.extras["token_series"], 78))
        level = alert_level(item, warn, critical)
        if level:
            lines.append(f"  ALERT: {'critical' if level == 2 else 'warning'}")
    return "\n".join(lines)


def provider_names(value: str) -> tuple[str, ...]:
    """Resolve --provider: 'all' auto-detects; otherwise comma-separated slugs."""
    if not value or value == "all":
        detected = detected_providers()
        return detected or ("Claude", "Codex")
    by_slug = {spec.slug: name for name, spec in PROVIDERS.items()}
    names: list[str] = []
    for part in str(value).replace(" ", "").lower().split(","):
        if not part:
            continue
        if part not in by_slug:
            raise SystemExit(
                f"ai-usage: unknown provider '{part}' (choose from all, {', '.join(by_slug)})")
        names.append(by_slug[part])
    return tuple(dict.fromkeys(names)) or provider_names("all")


EXPORT_COLUMNS = (
    "provider", "at_iso", "session", "input", "cached", "output",
    "reasoning", "total", "context_tokens", "context_percent", "cost",
)


def export_events(store: TokenHistoryStore, providers: tuple[str, ...], range_name: str,
                  fmt: str, now: float | None = None) -> str:
    """Render token-history events as CSV or JSONL text; numeric counters only, no transcript content."""
    now = now or time.time()
    rows: list[dict[str, Any]] = []
    for provider in providers:
        for event in store.events_in_range(provider, range_name, now):
            at = as_number(event.get("at"))
            at_iso = dt.datetime.fromtimestamp(at, dt.timezone.utc).isoformat() if at is not None else ""
            rows.append({**event, "provider": provider, "at_iso": at_iso})
    rows.sort(key=lambda row: as_number(row.get("at")) or 0)

    import io
    output = io.StringIO()
    if fmt == "jsonl":
        for row in rows:
            output.write(json.dumps(row, separators=(",", ":")))
            output.write("\n")
        return output.getvalue()
    writer = csv.writer(output)
    writer.writerow(EXPORT_COLUMNS)
    for row in rows:
        writer.writerow(["" if row.get(column) is None else row.get(column) for column in EXPORT_COLUMNS])
    return output.getvalue()


def run_export(args: argparse.Namespace) -> int:
    sys.stdout.write(export_events(
        TokenHistoryStore(), provider_names(args.provider), args.range, args.format
    ))
    return 0


def run_dashboard(args: argparse.Namespace) -> int:
    stop = threading.Event()
    paused_event = threading.Event()
    providers = provider_names(args.provider)
    refreshes = {name: threading.Event() for name in providers}
    store = Store(providers)
    history = HistoryStore()
    token_history = TokenHistoryStore()
    if "Codex" in providers:
        token_history.backfill_codex()
    if "Grok" in providers:
        token_history.backfill_grok()
    workers: list[threading.Thread] = []
    for name in providers:
        spec = PROVIDERS[name]
        if spec.kind == "claude":
            workers.append(ClaudeWorker(store, stop, refreshes[name], paused_event, history))
        elif spec.kind == "codex":
            workers.append(CodexWorker(
                store, stop, refreshes[name], paused_event, args.interval, history, token_history))
        elif spec.kind == "grok":
            workers.append(GrokWorker(
                store, stop, refreshes[name], paused_event, args.interval, history, token_history))
        elif spec.kind == "chats" and spec.home is not None:
            workers.append(ChatSessionsWorker(
                name, spec.home, store, stop, refreshes[name], paused_event,
                args.interval, history, token_history))
        elif spec.kind == "api" and name in API_POLLS:
            workers.append(ApiWorker(
                name, API_POLLS[name], store, stop, refreshes[name], paused_event,
                args.interval, history))
    for worker in workers:
        worker.start()

    token_range = args.range
    token_metric = args.metric
    token_cache: dict[str, dict[str, Any]] = {}
    last_token_summary = 0.0

    def dashboard_data(force: bool = False) -> dict[str, Snapshot]:
        nonlocal last_token_summary
        data = store.get()
        if force or time.monotonic() - last_token_summary >= 1:
            token_cache.clear()
            for name in providers:
                token_cache[name] = token_history.summary(name, token_range, token_metric)
            last_token_summary = time.monotonic()
        for name in providers:
            if name in token_cache:
                data[name].extras["token_series"] = token_cache[name]
        usage_totals = token_history.usage_totals(providers)
        for name in providers:
            data[name].extras["usage_totals"] = usage_totals
        return data

    def shutdown(*_: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    if args.check and args.watch:
        deadline = time.monotonic() + args.timeout if args.timeout is not None else None
        level = 0
        message: str | None = None
        try:
            while not stop.is_set():
                data = store.get()
                if all(data[name].status != "starting" for name in providers):
                    level, message = crossing_message(data, providers, args.warn, args.critical)
                    if level > 0:
                        break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                stop.wait(0.5)
        finally:
            stop.set()
            for worker in workers:
                worker.join(timeout=2)
            for worker in workers:
                if worker.is_alive() and isinstance(worker, CodexWorker):
                    worker.force_close()
                    worker.join(timeout=3)
        if level > 0 and message:
            print(message)
        return level

    if args.once or args.json or args.check or not (sys.stdin.isatty() and sys.stdout.isatty()):
        detail_wait = 15.0 if args.details and "Codex" in providers else args.wait
        deadline = time.monotonic() + max(args.wait, detail_wait)
        while time.monotonic() < deadline:
            data = store.get()
            ready = all(data[name].status != "starting" for name in providers)
            usage_done = (not args.details or "Codex" not in providers or
                          not data["Codex"].extras.get("usage_pending"))
            if ready and usage_done:
                break
            time.sleep(0.1)
        data = dashboard_data(force=True)
        stop.set()
        for worker in workers:
            worker.join(timeout=2)
        for worker in workers:
            if worker.is_alive() and isinstance(worker, CodexWorker):
                worker.force_close()
                worker.join(timeout=3)
        if args.json:
            print(json.dumps({name.lower(): snapshot_dict(data[name]) for name in providers}, indent=2))
        else:
            print(plain_output(
                data, providers, args.details, args.compact, args.graph, args.warn, args.critical
            ))
        level = max((alert_level(data[name], args.warn, args.critical) for name in providers), default=0)
        return level if args.check else 0

    palette = Palette(not args.no_color and "NO_COLOR" not in os.environ)
    old_term = termios.tcgetattr(sys.stdin.fileno())
    paused = False
    help_open = False
    details = args.details
    compact = args.compact
    graph = args.graph
    try:
        tty.setcbreak(sys.stdin.fileno())
        sys.stdout.write("\033[?1049h\033[?25l")
        sys.stdout.flush()
        while not stop.is_set():
            output = render(dashboard_data(), paused, help_open, palette, details, compact, graph,
                            providers, args.warn, args.critical)
            sys.stdout.write("\033[H" + "\n".join("\033[2K" + line for line in output.splitlines()))
            sys.stdout.write("\033[J")
            sys.stdout.flush()
            readable, _, _ = select.select([sys.stdin], [], [], 0.12)
            if not readable:
                continue
            key = sys.stdin.read(1)
            if key in ("q", "Q", "\x03"):
                stop.set()
            elif key in ("r", "R") and not paused:
                for event in refreshes.values():
                    event.set()
            elif key == " ":
                paused = not paused
                if paused:
                    paused_event.set()
                else:
                    paused_event.clear()
                if not paused:
                    for event in refreshes.values():
                        event.set()
            elif key in ("h", "H", "?"):
                help_open = not help_open
            elif key in ("d", "D"):
                details = not details
            elif key in ("c", "C"):
                compact = not compact
            elif key in ("g", "G"):
                graph = not graph
            elif key in ("t", "T"):
                token_metric = TOKEN_METRICS[(TOKEN_METRICS.index(token_metric) + 1) % len(TOKEN_METRICS)]
                last_token_summary = 0
            elif key in ("1", "2", "3", "4"):
                token_range = ("15m", "1h", "6h", "24h")[int(key) - 1]
                last_token_summary = 0
    finally:
        stop.set()
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_term)
        sys.stdout.write("\033[0m\033[?25h\033[?1049l")
        sys.stdout.flush()
        for worker in workers:
            worker.join(timeout=3)
        for worker in workers:
            if worker.is_alive() and isinstance(worker, CodexWorker):
                worker.force_close()
                worker.join(timeout=3)
    return 0


def apply_statusline_fix(settings: dict[str, Any], command: str) -> tuple[dict[str, Any], bool]:
    """Return (settings, changed) with statusLine set to the event-driven collector form.

    Only the statusLine key is touched; all other keys are preserved. changed is
    False when the statusLine already invokes this collector without a refreshInterval.
    """
    new_settings = dict(settings)
    desired = {"type": "command", "command": command}
    current = new_settings.get("statusLine") if isinstance(new_settings.get("statusLine"), dict) else None
    if current == desired:
        return new_settings, False
    new_settings["statusLine"] = desired
    return new_settings, True


def doctor(fix: bool = False) -> int:
    settings_path = HOME / ".claude" / "settings.json"
    if fix:
        command = f"{pathlib.Path(sys.argv[0]).resolve()} claude-statusline"
        settings = read_json(settings_path)
        settings = settings if isinstance(settings, dict) else {}
        new_settings, changed = apply_statusline_fix(settings, command)
        if not changed:
            print(f"Claude collector already configured: {command}")
        else:
            if settings_path.exists():
                backup = settings_path.with_name(settings_path.name + ".bak")
                shutil.copy2(settings_path, backup)
                print(f"Backed up existing settings to {backup}")
            settings_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(settings_path, new_settings)
            print(f"Wrote statusLine to {settings_path}: {command}")
        print()
    settings = read_json(settings_path) or {}
    statusline = settings.get("statusLine") if isinstance(settings.get("statusLine"), dict) else {}
    configured = "ai-usage claude-statusline" in str(statusline.get("command", ""))
    event_driven = not statusline.get("refreshInterval")
    checks = [
        ("ai-usage", pathlib.Path(sys.argv[0]).resolve()),
        ("Config", str(CONFIG_FILE) if CONFIG_FILE.exists() else "none (using defaults)"),
        ("Claude CLI", shutil.which("claude") or "missing"),
        ("Claude auth", claude_auth_state()),
        ("Claude collector", "configured" if configured else "not configured"),
        ("Claude updates", "event-driven" if event_driven else f"timer every {statusline.get('refreshInterval')}s (unsafe)"),
        ("Claude cache", str(CLAUDE_CACHE) if CLAUDE_CACHE.exists() else "waiting for first response"),
        ("Codex CLI", shutil.which("codex") or "missing"),
        ("Grok CLI", shutil.which("grok") or
         (str(GROK_HOME / "bin" / "grok") if (GROK_HOME / "bin" / "grok").exists() else "missing")),
        ("Grok billing", "seen in local logs" if read_grok_billing() else "waiting for a Grok session"),
        ("History", str(HISTORY_CACHE) if HISTORY_CACHE.exists() else "starts with first dashboard run"),
        ("Token history", str(TOKEN_HISTORY_CACHE) if TOKEN_HISTORY_CACHE.exists() else "starts with next response"),
    ]
    for name, spec in PROVIDERS.items():
        if spec.kind in ("claude", "codex", "grok"):
            continue
        if provider_detected(name):
            state = "detected"
        elif spec.env_keys:
            state = f"set {spec.env_keys[0]} to enable"
        else:
            state = f"no {spec.home} directory"
        checks.append((name, state))
    print(f"AI Usage doctor {VERSION}\n")
    for label, value in checks:
        print(f"{label:<18} {value}")
    return 0 if configured and shutil.which("codex") else 1


RESET_CACHE_FILES = (
    CLAUDE_CACHE, CLAUDE_LOCK, HISTORY_CACHE, HISTORY_LOCK,
    TOKEN_HISTORY_CACHE, TOKEN_HISTORY_LOCK,
)


def clear_cache(paths: tuple[pathlib.Path, ...]) -> list[tuple[str, str]]:
    """Delete each known cache file; report (path, "removed"|"absent"). Never touches config."""
    results: list[tuple[str, str]] = []
    for path in paths:
        existed = path.exists()
        path.unlink(missing_ok=True)
        results.append((str(path), "removed" if existed else "absent"))
    return results


def run_reset(args: argparse.Namespace) -> int:
    paths = RESET_CACHE_FILES
    present = sum(1 for path in paths if path.exists())
    if not args.yes:
        if not sys.stdin.isatty():
            print("ai-usage: refusing to delete caches without confirmation; pass --yes")
            return 1
        answer = input(f"Remove {present} cached files in {CACHE_DIR}? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Aborted; nothing was removed.")
            return 1
    for path, status in clear_cache(paths):
        print(f"{status:<8} {path}")
    print(f"Done; cleared cache in {CACHE_DIR} (config untouched).")
    return 0


def load_config() -> dict[str, Any]:
    """Read persisted preferences from CONFIG_FILE, ignoring unknown or invalid values."""
    raw = read_json(CONFIG_FILE)
    if not isinstance(raw, dict):
        return {}
    config: dict[str, Any] = {}
    provider = raw.get("provider")
    if isinstance(provider, str):
        slugs = {spec.slug for spec in PROVIDERS.values()} | {"all"}
        parts = [part for part in provider.replace(" ", "").lower().split(",") if part]
        if parts and all(part in slugs for part in parts):
            config["provider"] = provider
    if raw.get("range") in TOKEN_RANGES:
        config["range"] = raw["range"]
    if raw.get("metric") in TOKEN_METRICS:
        config["metric"] = raw["metric"]
    for key in ("warn", "critical", "interval"):
        number = as_number(raw.get(key))
        if number is not None:
            config[key] = number
    for key in ("details", "compact", "graph", "no_color"):
        if isinstance(raw.get(key), bool):
            config[key] = raw[key]
    return config


def build_parser() -> argparse.ArgumentParser:
    config = load_config()
    parser = argparse.ArgumentParser(
        description="Live AI plan usage in your terminal — Claude, Codex, Grok, Gemini, "
                    "Qwen, OpenRouter, Z.ai, DeepSeek, Kimi")
    parser.add_argument("command", nargs="?",
                        choices=("dashboard", "claude-statusline", "statusline", "doctor", "export", "reset"), default="dashboard")
    parser.add_argument("--once", action="store_true", help="print one snapshot and exit")
    parser.add_argument("--json", action="store_true", help="print one JSON snapshot and exit")
    parser.add_argument("--interval", type=float,
                        default=float(os.environ.get("AI_USAGE_CODEX_POLL", config.get("interval", 15))),
                        help="Codex/Grok refresh seconds (minimum 5; default 15)")
    parser.add_argument("--wait", type=float, default=8.0, help="one-shot startup wait seconds")
    parser.add_argument("--no-color", action="store_true", default=config.get("no_color", False),
                        help="disable ANSI color")
    parser.add_argument("--details", action="store_true", default=config.get("details", False),
                        help="show session, token, spend, and trend details")
    parser.add_argument("--compact", action="store_true", default=config.get("compact", False),
                        help="use one line per provider")
    parser.add_argument("--graph", action="store_true", default=config.get("graph", False),
                        help="show response-level token time-series graphs")
    parser.add_argument("--range", choices=tuple(TOKEN_RANGES), default=config.get("range", "1h"),
                        help="token graph range: 15m, 1h, 6h, or 24h (default: 1h)")
    parser.add_argument("--metric", choices=TOKEN_METRICS, default=config.get("metric", "rate"),
                        help="token graph metric (default: rate)")
    parser.add_argument("--provider", default=config.get("provider", "all"),
                        help="'all' (auto-detect) or comma-separated: "
                             + ", ".join(spec.slug for spec in PROVIDERS.values()))
    parser.add_argument("--format", choices=("csv", "jsonl"), default="csv",
                        help="export output format: csv or jsonl (default: csv)")
    parser.add_argument("--warn", type=float,
                        default=float(os.environ.get("AI_USAGE_WARN", config.get("warn", 70))),
                        help="warning threshold percentage (default: 70)")
    parser.add_argument("--critical", type=float,
                        default=float(os.environ.get("AI_USAGE_CRITICAL", config.get("critical", 90))),
                        help="critical threshold percentage (default: 90)")
    parser.add_argument("--yes", action="store_true",
                        help="reset: skip the confirmation prompt before removing cache files")
    parser.add_argument("--fix", action="store_true",
                        help="doctor: auto-install the event-driven Claude statusLine collector")
    parser.add_argument("--check", action="store_true",
                        help="one-shot health check; exit 1 on warning or 2 on critical usage")
    parser.add_argument("--watch", action="store_true",
                        help="with --check: poll until a provider reaches warning/critical, then exit with that code (ignored without --check)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="with --check --watch: exit 0 if no threshold is crossed within this many seconds")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "claude-statusline":
        return claude_statusline()
    if args.command == "statusline":
        return run_statusline(args)
    if args.command == "doctor":
        return doctor(fix=args.fix)
    if args.command == "export":
        return run_export(args)
    if args.command == "reset":
        return run_reset(args)
    if not (0 <= args.warn <= args.critical <= 100):
        raise SystemExit("ai-usage: require 0 <= --warn <= --critical <= 100")
    return run_dashboard(args)


if __name__ == "__main__":
    raise SystemExit(main())
