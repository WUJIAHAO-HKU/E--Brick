"""Upstream cached rejection sampling with native physics before each commit.

Only _try_adding_brick is extended. Upstream token sampling, temperature schedule,
rejected-set handling and KV save/rollback remain the released implementation.
No reference or retrieved geometry is read by this adapter.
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
    state = ctx["prefix"].copy()
    row = dict(
        **job,
        group=ctx["group"],
        root=ctx["root"],
        planning_status="RUNNING",
        state=state,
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
        candidate_attempts=[],
        eos_observed=False,
    )
    rt.row = row
    wrapped = rt.Guarded(rt.bare, lim["token_calls"])
    wrapped.deadline = rt.deadline
    rt.model.llm = wrapped
    model = rt.model
    cls = rt.geometry.BrickStructure
    sample_fn = model.generate_brick_with_rejection_sampling
    try_fn = model._try_adding_brick
    cap = model.max_bricks
    old = {
        k: model.__dict__.get(k)
        for k in ["generate_brick_with_rejection_sampling", "_try_adding_brick"]
    }
    owned = {k: k in model.__dict__ for k in old}

    def lines(bs):
        return bs.to_txt().strip().splitlines() if len(bs.bricks) else []

    def check_candidate(raw, bs, rejected):
        rt.guard()
        event = dict(raw=raw, prefix=lines(bs))
        row["candidate_attempts"].append(event)
        reason = try_fn(raw, bs, rejected)
        event["geometry_result"] = reason
        if reason != "success":
            event["result"] = reason
            return reason
        action = rt.geometry.Brick.from_txt(raw).to_txt().strip()
        ob = rt.check(event["prefix"] + [action], "online_prefix_candidate")
        event.update(action=action, check_index=rt.last_check_index)
        result = (
            "success"
            if checked(ob) and ob["status"] == "stable"
            else "physical_unstable" if checked(ob) else "physical_unknown"
        )
        event["result"] = result
        return result

    def sample(*args, **kwargs):
        rt.guard()
        bs = kwargs.get("bricks", args[1] if len(args) > 1 else None)
        assert bs is not None
        prefix = lines(bs)
        assert prefix == state
        prompt = kwargs.get("prompt", args[0] if args else None)
        event = dict(
            prefix=prefix.copy(),
            prompt_supplied=prompt is not None,
            kv_cache_present=rt.bare.kv_cache is not None,
            cache_tokens=(
                0 if rt.bare.input_ids_cache is None else int(rt.bare.input_ids_cache.shape[-1])
            ),
            attempt_start=len(row["candidate_attempts"]),
        )
        row["native_samples"].append(event)
        try:
            raw, rejections = sample_fn(*args, **kwargs)
            event.update(
                raw=raw, rejections=dict(rejections), attempt_end=len(row["candidate_attempts"])
            )
            if not raw:
                row["eos_observed"] = True
                event["status"] = "EOS"
                return raw, rejections
            # Upstream can return its final rejected candidate at the rejection limit.
            # Under a before-execution checking contract this must remain uncommitted.
            attempt = row["candidate_attempts"][-1]
            if (
                attempt["result"] != "success"
                or attempt["prefix"] != prefix
                or attempt["raw"] != raw
            ):
                event["status"] = "REJECTION_EXHAUSTED"
                raise RuntimeError("candidate_rejection_budget")
            action = attempt["action"]
            state.append(action)
            row["executions"].append(
                dict(
                    prefix=prefix,
                    state=state.copy(),
                    action=action,
                    source="upstream_checked",
                    program_id=None,
                    check_index=attempt["check_index"],
                )
            )
            event["status"] = "COMMITTED"
            return raw, rejections
        except BaseException as ex:
            event.update(error=repr(ex))
            raise

    try:
        for k in range(1, len(state) + 1):
            ob = rt.check(state[:k], "initial_prefix")
            if not checked(ob) or ob["status"] != "stable":
                row["planning_status"] = "INITIAL_NOT_VERIFIED_STABLE"
                raise StopIteration
        rt.torch.manual_seed(job["seed"])
        model._try_adding_brick = check_candidate
        model.generate_brick_with_rejection_sampling = sample
        model.max_bricks = lim["max_new_placements"]
        bs, _ = model._generate_structure(
            ctx["caption"], starting_bricks=cls.from_txt("\n".join(state))
        )
        assert lines(bs) == state
        row["planning_status"] = (
            "NATIVE_STABLE_EOS" if row["eos_observed"] else "PLACEMENT_CAP_CENSORED"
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
        for k in old:
            if owned[k]:
                setattr(model, k, old[k])
            elif k in model.__dict__:
                delattr(model, k)
        model.max_bricks = cap
        row.update(
            state=state.copy(),
            prefix_preserved=state[: len(ctx["prefix"])] == ctx["prefix"],
            planning_seconds=time.perf_counter() - start,
            token_calls=wrapped.calls,
            new_placements=len(state) - len(ctx["prefix"]),
            protocol_sha256=rt.cfg["protocol_sha256"],
            state_provenance="Only native-geometry and definitive-static-checked candidate commits; incomplete or rejected candidates never installed",
        )
        model.llm = rt.bare
        rt.clear()
    return row
