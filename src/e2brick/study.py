"""Run sealed schedules and score their outputs against separate references."""

import collections
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .geometry_eval import metrics, occupancy

LIMITS = dict(
    planning_seconds=120,
    token_calls=16000,
    online_static_calls=1800,
    max_new_placements=96,
    max_decisions=32,
    max_rollbacks=12,
    audit_seconds=480,
    audit_requests=3600,
)
ARMS = {
    "no_experience",
    "trajectory_only",
    "full_experience",
    "native_prefix_checked",
    "original_brickgpt",
    "stable_shared_prior",
}
QUERY_FIELDS = {"id", "root", "group", "caption", "family", "prefix", "object_id"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, record):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def queries_by_id(contexts):
    queries = {}
    for context in contexts:
        query = {key: value for key, value in context.items() if key in QUERY_FIELDS}
        name = query["id"]
        if name in queries:
            raise ValueError(f"Duplicate query ID {name}")
        if len(query["prefix"]) != 4:
            raise ValueError(f"{name} needs exactly four supplied bricks")
        occupancy(query["prefix"])
        query.setdefault("group", name)
        query.setdefault("root", name)
        queries[name] = query
    return queries


@contextmanager
def run_directory(output, lock):
    import fcntl

    lock_path = Path(lock).expanduser()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=False)
        yield folder


def protocol(path):
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    cfg["protocol_sha256"] = hashlib.sha256(raw).hexdigest()
    cfg["limits"] = dict(LIMITS, **cfg.get("limits", {}))
    cfg.setdefault("version", "trajectory_policy_test_20261111_v2")
    cfg.setdefault("device", "cuda")
    queries = queries_by_id(cfg["contexts"])
    jobs = cfg["schedule"]
    indices = [job["index"] for job in jobs]
    if (
        not jobs
        or len(indices) != len(set(indices))
        or any(type(i) is not int or i < 0 for i in indices)
    ):
        raise ValueError("Schedule must contain unique, nonnegative integer indices")
    for job in jobs:
        if job["context"] not in queries:
            raise ValueError(f"Unknown scheduled query {job['context']}")
    return cfg, queries


def run(path, output, lock, backend, model_path=None, checker_python=None):
    cfg, queries = protocol(path)
    jobs = [
        job
        for job in cfg["schedule"]
        if (job["arm"] == "stable_shared_prior") == (backend == "stable")
    ]
    if not jobs:
        raise ValueError(f"Schedule contains no jobs for the {backend} backend")
    factorial_arms = set(cfg.get("arm_configs", {}))
    if any(job["arm"] not in ARMS | factorial_arms for job in jobs):
        raise ValueError("Schedule contains an unknown arm")
    if any(job["arm"] == "full_experience" for job in jobs) and not cfg.get("preference"):
        raise ValueError("full_experience requires a fitted preference head")
    if factorial_arms and any(job["arm"] not in factorial_arms for job in jobs):
        raise ValueError("Use a separate schedule for the factorial study")
    if backend == "stable":
        if model_path is None or checker_python is None:
            raise ValueError("STABLE requires --stable-model and --checker-python")
        from .stable_baseline import Runtime

        cfg["stable_model"] = str(model_path)
        cfg["checker_python"] = str(checker_python)
    else:
        from . import original_adapter, prefix_adapter

        if factorial_arms:
            from .factorial_runtime import Runtime
        else:
            from .trajectory_runtime import Runtime

    with run_directory(output, lock) as folder:
        runtime = Runtime(cfg)
        try:
            save(
                folder / "runtime.json",
                dict(
                    identity=runtime.identity,
                    source=getattr(runtime, "upstream", None),
                    model_load_seconds=getattr(
                        runtime, "model_load_seconds", getattr(runtime, "load_seconds", None)
                    ),
                    protocol_sha256=cfg["protocol_sha256"],
                ),
            )
            for job in jobs:
                context = queries[job["context"]]
                if backend == "stable":
                    row = runtime.audit(runtime.run(context, job), context)
                else:
                    adapter = {
                        "native_prefix_checked": prefix_adapter,
                        "original_brickgpt": original_adapter,
                    }.get(job["arm"])
                    planning = (
                        adapter.run(runtime, context, job) if adapter else runtime.run(context, job)
                    )
                    row = runtime.audit(planning)
                row["protocol_sha256"] = cfg["protocol_sha256"]
                save(folder / f"{job['index']:04d}.json", row)
                print(job["index"], job["arm"], row["status"], flush=True)
                if (
                    row["planning_status"] in {"UNKNOWN", "INTERRUPTED"}
                    or row["audit_status"] != "COMPLETE"
                    or row["audit_disagreements"]
                ):
                    raise RuntimeError(f"Trial {job['index']} recorded an execution or audit error")
        finally:
            runtime.close()


def collect(path, demonstrations, output, lock):
    from .collection import episode
    from .trajectory_runtime import Runtime

    cfg, queries = protocol(path)
    if not cfg.get("preference"):
        raise ValueError("Collection requires the fitted behavior-policy preference head")
    teachers = {
        record["context"]: record["state"] for record in load(demonstrations)["trajectories"]
    }
    with run_directory(output, lock) as folder:
        runtime = Runtime(cfg)
        try:
            for job in cfg["schedule"]:
                context = queries[job["context"]]
                row = episode(runtime, context, teachers[context["id"]], job)
                save(folder / f"{job['index']:04d}.json", row)
                print(job["index"], context["id"], row["status"], flush=True)
                if (
                    row["planning_status"] in {"UNKNOWN", "INTERRUPTED"}
                    or row["audit_status"] != "COMPLETE"
                    or row["audit_disagreements"]
                ):
                    raise RuntimeError(
                        f"TRAIN episode {job['index']} recorded an execution or audit error"
                    )
        finally:
            runtime.close()


def evaluate(path, references, trial_paths, output, baseline):
    cfg, queries = protocol(path)
    reference = {row["id"]: row["reference"] for row in load(references)["objects"]}
    trials = {int(p.stem): load(p) for p in trial_paths}
    if len(trials) != len(trial_paths) or set(trials) != {job["index"] for job in cfg["schedule"]}:
        raise ValueError("Provide exactly one result for each scheduled trial")
    rows = []
    for job in cfg["schedule"]:
        row = trials[job["index"]]
        if (
            any(row[key] != value for key, value in job.items())
            or row["protocol_sha256"] != cfg["protocol_sha256"]
        ):
            raise ValueError(f"Trial {job['index']} does not match the schedule and protocol")
        context = queries[job["context"]]
        state, prefix = row["state"], context["prefix"]
        preserved = state[: len(prefix)] == prefix
        try:
            if not row.get("native_syntax_valid", True):
                raise ValueError("Native parser rejected output")
            iou = metrics(state, reference[context["id"]], prefix)["iou"]
            valid = True
        except ValueError:
            iou, valid = 0.0, False
        checked_path = valid and preserved and row["final_path_independently_verified_stable"]
        last = row["audit_records"][-1]["result"] if row.get("audit_records") else {}
        last_check = last.get("check", {})
        final = (
            valid
            and preserved
            and last_check.get("complete")
            and last_check.get("status") == "stable"
            and bool(last_check.get("scores"))
            and (last_check.get("solver") or {}).get("status") == "optimal"
            and not last.get("geometry", {}).get("faults", True)
        )
        ended = row.get("terminal_kind") in {
            "completed_success_program",
            "sampled_model_eos",
        } or row.get("eos_observed")
        rows.append(
            dict(
                job,
                iou=iou,
                verified_path=bool(checked_path),
                verified_target=bool(checked_path and iou >= 0.5),
                final_only_target=bool(final and iou >= 0.5),
                terminated_target=bool(checked_path and iou >= 0.5 and ended),
                seconds=row["seconds"],
                planning_seconds=row["planning_seconds"],
                token_calls=row["token_calls"],
            )
        )

    metrics_to_report = (
        "seconds",
        "planning_seconds",
        "token_calls",
        "iou",
        "verified_path",
        "verified_target",
        "final_only_target",
        "terminated_target",
    )
    arms = collections.defaultdict(dict)
    for row in rows:
        key = row["context"], row["seed"]
        if key in arms[row["arm"]]:
            raise ValueError(f"Duplicate query/seed in arm {row['arm']}")
        arms[row["arm"]][key] = row
    summary = {
        arm: dict(
            n=len(by_job),
            **{k: float(np.mean([r[k] for r in by_job.values()])) for k in metrics_to_report},
        )
        for arm, by_job in arms.items()
    }
    if baseline not in arms:
        raise ValueError(f"Baseline {baseline} does not occur in the schedule")
    rng = np.random.default_rng(cfg.get("bootstrap_seed", 6111191))
    contrasts = {}
    for arm, by_job in arms.items():
        if arm == baseline:
            continue
        control = arms[baseline]
        if by_job.keys() != control.keys():
            raise ValueError(f"Arm {arm} and {baseline} need matched query/seed pairs")
        contrasts[arm] = {}
        for metric in metrics_to_report:
            groups = collections.defaultdict(list)
            for key in sorted(by_job):
                groups[key[0]].append(float(by_job[key][metric]) - float(control[key][metric]))
            values = np.array([np.mean(group) for group in groups.values()])
            draws = rng.choice(values, (10_000, len(values))).mean(axis=1)
            contrasts[arm][metric] = dict(
                difference=float(values.mean()),
                objects=len(values),
                object_bootstrap95=np.quantile(draws, [0.025, 0.975]).tolist(),
            )
    save(output, dict(baseline=baseline, summary=summary, contrasts=contrasts, rows=rows))
