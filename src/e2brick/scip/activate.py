"""Opt-in binding of the original BrickGPT stability function to SCIP."""

import hashlib
import importlib
import json
import math
import os
import time
from collections import OrderedDict
from dataclasses import asdict
from functools import wraps
from pathlib import Path
import types
from tempfile import gettempdir

from . import backend

# Filled from the audited source; fail closed on a changed formulation.
SOURCE_SHA256 = "1dd9b45b6785d29dc4bc8d2be5ef6706e9fa51a2b04deed0b4fe88db723baf38"
_enabled = False
_cache = OrderedDict()


def enable():
    global _enabled
    if _enabled:
        return
    upstream = importlib.import_module("brickgpt.stability_analysis.stability_analysis")
    actual = hashlib.sha256(Path(upstream.__file__).read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise RuntimeError(
            "Upstream stability source changed; re-audit the SCIP adapter before enabling it."
        )
    limit = float(os.environ.get("BRICKGPT_SCIP_TIME_LIMIT", "3"))
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("BRICKGPT_SCIP_TIME_LIMIT must be positive and finite")
    backend.TIME_LIMIT = limit
    original = upstream.stability_score
    namespace = dict(original.__globals__, gp=backend, GRB=backend.GRB)
    adapted = types.FunctionType(
        original.__code__, namespace, original.__name__, original.__defaults__
    )

    @wraps(original)
    def cached_score(brick_structure, brick_library, cfg=original.__defaults__[0]):
        payload = {"bricks": brick_structure, "brick_library": brick_library, "config": asdict(cfg)}
        # Preserve construction order as it can affect which optimal solution is returned.
        encoded = json.dumps(payload).encode()
        key = hashlib.sha256(encoded).hexdigest()
        use_cache = not cfg.print_log and not cfg.visualize
        if use_cache and key in _cache:
            result, diagnostics = _cache[key]
            _cache.move_to_end(key)
            record = dict(diagnostics, cache_hit=True)
            backend.RUNS.append(record)
            log = os.environ.get("BRICKGPT_SCIP_LOG")
            if log:
                with open(log, "a") as f:
                    f.write(json.dumps(record) + "\n")
            return (result[0].copy(), *result[1:])
        capture = os.environ.get("BRICKGPT_SCIP_CAPTURE_DIR")
        if capture:
            directory = Path(capture)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{key}.json").write_bytes(encoded)
        try:
            result = adapted(brick_structure, brick_library, cfg)
        except RuntimeError as error:
            directory = Path(
                os.environ.get(
                    "BRICKGPT_SCIP_FAILURE_DIR", str(Path(gettempdir()) / "e2brick-scip-failures")
                )
            )
            try:
                directory.mkdir(parents=True, exist_ok=True)
                saved = directory / f"{time.time_ns()}-{key[:12]}.json"
                saved.write_bytes(encoded)
            except OSError:
                raise RuntimeError(f"{error} Candidate saving also failed.") from error
            raise RuntimeError(f"{error} Candidate saved for diagnosis: {saved}") from error
        if use_cache:
            _cache[key] = ((result[0].copy(), *result[1:]), dict(backend.RUNS[-1]))
            if len(_cache) > 16:
                _cache.popitem(last=False)
        return result

    # Only this computation's imported bindings change; no sys.modules gurobipy spoofing.
    package = importlib.import_module("brickgpt.stability_analysis")
    data = importlib.import_module("brickgpt.data.brick_structure")
    upstream.stability_score = package.stability_score = data.stability_score = cached_score
    _enabled = True
