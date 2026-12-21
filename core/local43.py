"""Disable optional analytics for this process. Do not touch global user settings."""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
from pathlib import Path

_local = None
_http_allowed = False
blocked = []


def guard(event, args):
    if _http_allowed:
        return
    if event in ("socket.connect", "socket.sendto") and args[0].family in (socket.AF_INET, socket.AF_INET6):
        blocked.append(event)
        raise PermissionError("R6 local inference does not use Internet connections")
    if event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        blocked.append(event)
        raise PermissionError("R6 local inference does not resolve Internet hosts")


def configure(qwen=False):
    global _local, _http_allowed
    _http_allowed = bool(qwen)
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "False"
    if _local is not None:
        return
    sys.addaudithook(guard)
    _local = tempfile.TemporaryDirectory(prefix="as2_yolo_local_")
    os.environ["YOLO_CONFIG_DIR"] = _local.name
    d = Path(_local.name) / "Ultralytics"
    d.mkdir()
    root = Path(__file__).resolve().parents[1]
    data = dict(
        settings_version="0.0.6",
        datasets_dir=str(root / "datasets"),
        weights_dir=str(root / "weights"),
        runs_dir=str(root / "runs"),
        uuid="0" * 64,
        api_key="",
        openai_api_key="",
    )
    data.update(
        {
            k: False
            for k in "sync clearml comet dvc hub mlflow neptune raytune tensorboard wandb vscode_msg openvino_msg".split()
        }
    )
    (d / "settings.json").write_text(json.dumps(data), encoding="utf8")


def verify_policy():
    from ultralytics import SETTINGS

    if SETTINGS.get("sync") or SETTINGS.get("hub") or os.environ.get("OPENVINO_TELEMETRY_OPTOUT") != "1":
        raise RuntimeError("Local analytics opt-out could not be confirmed with these package versions")
