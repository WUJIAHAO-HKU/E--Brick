"""Command line entry points for E²-Brick training and inference."""

import argparse
import os
from pathlib import Path

from . import study


def qualify(args):
    from .demonstrations import qualify_prefix
    from .physics import Physics
    from .provenance import brickgpt_source

    brickgpt_source()
    physics = Physics(max_calls=100_000)
    contexts = study.queries_by_id(study.load(args.queries))
    for query in contexts.values():
        prefix = qualify_prefix(physics, query["prefix"])
        if prefix is not None:
            query["prefix"] = prefix
        query["prefix_available"] = prefix is not None
    study.save(args.output, list(contexts.values()))


def retrieve(args):
    from .goal_prior import GoalBank
    from .trajectory_policy import Programs

    bank = GoalBank(args.train_bank)
    library = Programs(args.programs)
    contexts = study.queries_by_id(study.load(args.queries))
    goals, programs = {}, {}
    for query in contexts.values():
        query_id = query["id"]
        excluded = [query["object_id"]] if "object_id" in query else []
        _, goals[query_id] = bank.query(query, excluded_objects=excluded)
        programs[query_id] = library.query(query, goals[query_id])
    study.save(args.output, dict(contexts=list(contexts.values()), goals=goals, programs=programs))


def fit(args):
    from .collection import fit_preferences

    cfg = study.load(args.protocol)
    objects = {row["id"]: row for row in study.load(args.train_objects)["objects"]}
    episodes = [study.load(p) for p in sorted(args.episodes.glob("[0-9]*.json"))]
    history = study.load(args.historical_pairs) if args.historical_pairs else None
    model, pairs = fit_preferences(episodes, objects, cfg["goals"], history)
    args.output.mkdir(parents=True, exist_ok=False)
    study.save(args.output / "preference.json", model)
    study.save(args.output / "pairs.json", {"pairs": pairs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    bank = sub.add_parser(
        "build-train-bank", help="Build retrieval bank from official TRAIN parquet shards"
    )
    bank.add_argument("shards", type=Path, nargs="+")
    bank.add_argument("--output", type=Path, required=True)

    teach = sub.add_parser(
        "build-demonstrations", help="Build and independently replay TRAIN demonstrations"
    )
    teach.add_argument("train_objects", type=Path)
    teach.add_argument("--output", type=Path, required=True)

    library = sub.add_parser(
        "compile-programs", help="Compile complete checked TRAIN demonstrations"
    )
    library.add_argument("demonstrations", type=Path)
    library.add_argument("--output", type=Path, required=True)

    order = sub.add_parser("qualify", help="Qualify an ordering of the supplied four bricks")
    order.add_argument("queries", type=Path)
    order.add_argument("--output", type=Path, required=True)

    retrieval = sub.add_parser(
        "retrieve", help="Retrieve TRAIN goals and transfer demonstration order"
    )
    retrieval.add_argument("queries", type=Path)
    retrieval.add_argument("--train-bank", type=Path, required=True)
    retrieval.add_argument("--programs", type=Path, required=True)
    retrieval.add_argument("--output", type=Path, required=True)

    model_lock = Path(
        os.environ.get("E2BRICK_MODEL_LOCK", Path.home() / ".cache/e2brick/model.lock")
    )
    run = sub.add_parser("run", help="Run the selected backend's trials from a supplied protocol")
    run.add_argument("protocol", type=Path)
    run.add_argument("--backend", choices=["brickgpt", "stable"], default="brickgpt")
    run.add_argument("--stable-model", type=Path)
    run.add_argument("--checker-python", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--lock", type=Path, default=model_lock)

    collect = sub.add_parser("collect", help="Collect and cold-audit paired TRAIN proposals")
    collect.add_argument("protocol", type=Path)
    collect.add_argument("--demonstrations", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--lock", type=Path, default=model_lock)

    train = sub.add_parser(
        "fit-preference", help="Fit the linear preference head from audited TRAIN proposals"
    )
    train.add_argument("protocol", type=Path)
    train.add_argument("--train-objects", type=Path, required=True)
    train.add_argument("--episodes", type=Path, required=True)
    train.add_argument("--historical-pairs", type=Path)
    train.add_argument("--output", type=Path, required=True)

    evaluate = sub.add_parser(
        "evaluate", help="Score all scheduled trials with separate reference geometry"
    )
    evaluate.add_argument("protocol", type=Path)
    evaluate.add_argument("--references", type=Path, required=True)
    evaluate.add_argument("--trials", type=Path, nargs="+", required=True)
    evaluate.add_argument("--baseline", required=True)
    evaluate.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "build-train-bank":
        from .goal_prior import build_train_bank

        build_train_bank(args.shards, args.output)
    elif args.command == "build-demonstrations":
        from .demonstrations import build_demonstrations

        build_demonstrations(args.train_objects, args.output)
    elif args.command == "compile-programs":
        from .trajectory_policy import compile_library

        compile_library(args.demonstrations, args.output)
    elif args.command == "qualify":
        qualify(args)
    elif args.command == "retrieve":
        retrieve(args)
    elif args.command == "run":
        study.run(
            args.protocol,
            args.output,
            args.lock,
            args.backend,
            args.stable_model,
            args.checker_python,
        )
    elif args.command == "collect":
        study.collect(args.protocol, args.demonstrations, args.output, args.lock)
    elif args.command == "fit-preference":
        fit(args)
    else:
        study.evaluate(args.protocol, args.references, args.trials, args.output, args.baseline)
