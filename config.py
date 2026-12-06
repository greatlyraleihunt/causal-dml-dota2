"""Единая точка настройки путей проекта wadjet-dml.

Все скрипты репозитория берут пути отсюда. Если данные лежат не в data/,
переопредели их переменными окружения WADJET_WIDE и WADJET_EXTRAS -
править код не нужно.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# --- входные данные ---
WIDE_PATH = Path(os.environ.get("WADJET_WIDE", DATA_DIR / "matches_wide.csv"))
EXTRAS_PATH = Path(os.environ.get("WADJET_EXTRAS", DATA_DIR / "draft_extras.csv"))
HEROES_META = DATA_DIR / "heroes_meta.json"

# --- результаты run_dml (создаются при прогоне) ---
RESULTS_DIR = ROOT / "result_draft"       # draft-режим (по умолчанию)
RESULTS_SLOT_DIR = ROOT / "result_slot"   # slot/full-режим (--mode side/pooled для стороны)

# --- пороги длительности матча (в секундах, как в run_dml) ---
SHORT_MAX = 30 * 60
MID_MAX = 45 * 60
