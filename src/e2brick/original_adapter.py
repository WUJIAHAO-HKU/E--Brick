"""Prefix-initialized upstream BrickGPT methods with common outer budgets.

The original generation, rejection and physics-rollback methods are called directly.
Instrumentation records outputs; independent prefix auditing never guides generation.
"""

import time, traceback


def run(rt, ctx, job):
    from .physics import checked

    lim = rt.cfg["limits"]
    start = time.perf_counter()
    rt.ctx = ctx
    rt.deadline = start + lim["planning_seconds"]
    rt.clear()
    rt.cache = {}
    rt.blocked = {}
    row = dict(
        **job,
        group=ctx["group"],
        root=ctx["root"],
        planning_status="RUNNING",
        state=ctx["prefix"].copy(),
        checks=[],
        check_uses=[],
        seeds=[],
        decisions=[],
        rollbacks=[],
        executions=[],
        prior_corrections=[],
        failed_edges=[],
        online_static_calls=0,
        cache_hits=0,
        native_samples=[],
        native_events=[],
        native_cycles=[],
        native_placements=[],
        eos_observed=False,
    )
    rt.row = row
    native_before = len(rt.phy.scip.backend.RUNS)
    wrapped = rt.Guarded(rt.bare, lim["token_calls"])
    wrapped.deadline = rt.deadline
    rt.model.llm = wrapped
    model = rt.model
    cls = rt.geometry.BrickStructure
    sample_fn = model.generate_brick_with_rejection_sampling
    scores_fn = cls.stability_scores
    stable_fn = cls.is_stable
    old_cap = model.max_bricks
    old_regens = model.max_regenerations
    own_sample = "generate_brick_with_rejection_sampling" in model.__dict__
    old_override = model.__dict__.get("generate_brick_with_rejection_sampling")
    nested = [False]
    latest = ctx["prefix"].copy()
    structure = None
    installed = False

    def lines(bs):
        return bs.to_txt().strip().splitlines() if len(bs.bricks) else []

    def static_guard():
        rt.guard()
        if row["online_static_calls"] >= lim["online_static_calls"]:
            raise RuntimeError("online_static_budget")
        row["online_static_calls"] += 1

    def scores(bs):
        latest[:] = lines(bs)
        if not nested[0]:
            static_guard()
        e = dict(kind="scores", state=lines(bs))
        row["native_events"].append(e)
        try:
            result = scores_fn(bs)
            e.update(
                status="scored",
                per_brick=[float(result[b.slice].max()) for b in bs.bricks],
                maximum=float(result.max()),
            )
            return result
        except Exception as ex:
            e.update(status="exception", error=repr(ex))
            raise

    def stable(bs):
        latest[:] = lines(bs)
        static_guard()
        e = dict(kind="is_stable", state=lines(bs))
        row["native_events"].append(e)
        nested[0] = True
        try:
            result = stable_fn(bs)
            e.update(status="returned", value=bool(result))
            return result
        except Exception as ex:
            e.update(status="exception", error=repr(ex))
            raise
        finally:
            nested[0] = False

    def sample(*args, **kwargs):
        rt.guard()
        bs = kwargs.get("bricks", args[1] if len(args) > 1 else None)
        assert bs is not None
        prefix = lines(bs)
        latest[:] = prefix
        event = dict(prefix=prefix.copy(), cycle=len(row["native_cycles"]))
        row["native_samples"].append(event)
        try:
            raw, rejections = sample_fn(*args, **kwargs)
            event.update(raw=raw, eos=not bool(raw), rejections=dict(rejections), status="returned")
            if raw:
                action = rt.geometry.Brick.from_txt(raw).to_txt().strip()
                latest[:] = prefix + [action]
                row["native_placements"].append(
                    dict(prefix=prefix, state=latest.copy(), action=action)
                )
            return raw, rejections
        except Exception as ex:
            event.update(status="exception", error=repr(ex))
            raise

    try:
        for k in range(1, len(ctx["prefix"]) + 1):
            obs = rt.check(ctx["prefix"][:k], "initial_prefix")
            if not checked(obs) or obs["status"] != "stable":
                row["planning_status"] = "INITIAL_NOT_VERIFIED_STABLE"
                raise StopIteration
        rt.torch.manual_seed(job["seed"])
        model.max_regenerations = lim["max_rollbacks"]
        model.generate_brick_with_rejection_sampling = sample
        cls.stability_scores = scores
        cls.is_stable = stable
        installed = True
        structure = cls.from_txt("\n".join(ctx["prefix"]))
        max_total = len(ctx["prefix"]) + lim["max_new_placements"]
        for regen in range(model.max_regenerations + 1):
            rt.guard()
            model.max_bricks = max(0, max_total - len(structure.bricks))
            first = len(row["native_samples"])
            row["eos_observed"] = False
            structure, rejections = model._generate_structure(
                ctx["caption"], starting_bricks=structure
            )
            latest[:] = lines(structure)
            samples = row["native_samples"][first:]
            eos = bool(samples and samples[-1].get("eos"))
            row["eos_observed"] = eos
            row["native_cycles"].append(
                dict(
                    regeneration=regen,
                    state=latest.copy(),
                    eos=eos,
                    rejections=dict(rejections),
                    samples=[first, len(row["native_samples"])],
                )
            )
            if model._is_stable(structure):
                row["planning_status"] = "STABLE_EOS" if eos else "STABLE_CAP_CENSORED"
                break
            if regen == model.max_regenerations:
                row["planning_status"] = "FINAL_NATIVE_UNSTABLE"
                break
            prior = latest.copy()
            structure = model._remove_all_bricks_after_first_unstable_brick(structure)
            latest[:] = lines(structure)
            row["eos_observed"] = False
            row["rollbacks"].append(
                dict(reason="upstream_physics_rollback", from_state=prior, to_state=latest.copy())
            )
    except StopIteration:
        pass
    except BaseException as ex:
        row.update(
            planning_status=(
                "INTERRUPTED"
                if isinstance(ex, KeyboardInterrupt)
                else "BUDGET_CENSORED" if "budget" in str(ex) else "UNKNOWN"
            ),
            error=repr(ex),
            traceback=traceback.format_exc(),
            eos_observed=False,
        )
    finally:
        if installed:
            cls.stability_scores = scores_fn
            cls.is_stable = stable_fn
            if own_sample:
                model.generate_brick_with_rejection_sampling = old_override
            else:
                del model.generate_brick_with_rejection_sampling
        model.max_bricks = old_cap
        model.max_regenerations = old_regens
        row.update(
            state=latest.copy(),
            prefix_preserved=latest[: len(ctx["prefix"])] == ctx["prefix"],
            planning_seconds=time.perf_counter() - start,
            token_calls=wrapped.calls,
            online_solver_calls=len(rt.phy.scip.backend.RUNS) - native_before,
            new_placements=len(latest) - len(ctx["prefix"]),
            protocol_sha256=rt.cfg["protocol_sha256"],
            state_provenance="Latest actually returned placement or completed original rollback; all partial outcomes retained",
        )
        model.llm = rt.bare
        rt.clear()
    return row
