"""Budgeted BrickGPT sampling and independent retained-prefix auditing."""

import hashlib
import json
import multiprocessing
import time

from .physics import check, checked, geometry, Physics


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def seed(v):
    return int(digest(v)[:8], 16)


class Metered:
    """Count actual one-token upstream generation calls, including rejected bricks."""

    def __init__(self, llm, limit):
        self.llm = llm
        self.limit = limit
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def __call__(self, *args, **kwargs):
        if self.calls >= self.limit:
            raise RuntimeError("generation_token_budget")
        self.calls += 1
        return self.llm(*args, **kwargs)


def prompt_for(model, caption, prefix):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": model.instruction_fn(caption)},
        {"role": "assistant", "content": "\n".join(prefix) + "\n"},
    ]
    return model.llm.tokenizer.apply_chat_template(
        messages, continue_final_message=True, return_tensors="pt"
    )


class Guarded(Metered):
    deadline = float("inf")

    def __call__(self, *args, **kwargs):
        if time.perf_counter() >= self.deadline:
            raise RuntimeError("wall_budget")
        return super().__call__(*args, **kwargs)


class ScoredCalls:
    """Observe the masked sampling distribution without changing sampled tokens."""

    def __init__(self, inner):
        self.inner = inner
        self.logps = []

    def __getattr__(self, n):
        return getattr(self.inner, n)

    def __call__(self, *args, **kwargs):
        import torch

        logits = []
        temp = kwargs.get("temperature", 1.0)

        def capture(input_ids, scores):
            logits.append(torch.log_softmax(scores / temp, dim=-1).detach())
            return scores

        old = kwargs["logits_processor"]
        kwargs["logits_processor"] = type(old)(list(old) + [capture])
        out = self.inner(*args, **kwargs)
        assert len(out) == 1 and len(logits) == 1
        self.logps.append(float(logits[0][0, int(out[0])].cpu()))
        return out


class RetainedAudit:
    def ask_audit(self, state):
        self.conn.send(dict(state=state, kind="native"))
        if not self.conn.poll(120):
            raise RuntimeError("independent_audit_worker_timeout")
        return self.conn.recv()

    def audit(self, row):
        start = time.perf_counter()
        records = []
        mismatch = []
        final = []
        count = 0
        lim = self.cfg["limits"]
        by = {}
        for e in row["checks"]:
            e.pop("audit_verified", None)
            by.setdefault(digest(e["state"]), []).append(e)
        row.update(
            audit_scope="Independent cold-process replay of every retained-path prefix; all proposals online native-checked, unselected proposals not replayed; no TEST feedback training",
            audit_status="RUNNING",
            audit_records=records,
        )
        try:
            for k in range(1, len(row["state"]) + 1):
                if (
                    time.perf_counter() - start >= lim["audit_seconds"]
                    or count >= lim["audit_requests"]
                ):
                    raise RuntimeError("independent_audit_budget")
                st = row["state"][:k]
                ans = self.ask_audit(st)
                count += 1
                records.append(dict(kind="native", state=st, result=ans))
                obs = ans.get("check", {})
                valid = bool(
                    checked(obs)
                    and obs["status"] == "stable"
                    and not ans.get("geometry", {}).get("faults", True)
                )
                final.append(valid)
                for e in by.get(digest(st), []):
                    old = e.get("check", {})
                    ok = bool(
                        checked(obs)
                        and old.get("status") == obs.get("status")
                        and len(old.get("scores", [])) == len(obs.get("scores", []))
                        and all(
                            abs(x - y) < 1e-6
                            for x, y in zip(old.get("scores", []), obs.get("scores", []))
                        )
                    )
                    e["audit_verified"] = ok
                    if e["known"] and not ok:
                        mismatch.append(dict(kind="retained_native_label", state=st))
            row.update(
                final_path_independently_verified_stable=bool(final) and all(final),
                audit_disagreements=mismatch,
                audit_status="COMPLETE",
                audit_static_calls=count,
            )
            endpoint = (
                row["planning_status"] in ["NATIVE_STABLE_EOS", "STABLE_EOS"]
                and row["final_path_independently_verified_stable"]
                and not mismatch
            )
            row["status"] = (
                "ALL_PREFIX_VERIFIED_STABLE_EOS"
                if endpoint
                else "AUDIT_DISAGREEMENT" if mismatch else row["planning_status"]
            )
        except BaseException as e:
            row.update(
                audit_status=(
                    "INTERRUPTED"
                    if isinstance(e, KeyboardInterrupt)
                    else "BUDGET_CENSORED" if "budget" in str(e) else "FAILED"
                ),
                audit_error=repr(e),
                audit_static_calls=count,
                final_path_independently_verified_stable=False,
                audit_disagreements=mismatch,
                status="AUDIT_INCOMPLETE",
            )
        row.update(
            audit_seconds=time.perf_counter() - start,
            seconds=row["planning_seconds"] + time.perf_counter() - start,
            static_calls=row["online_static_calls"] + count,
        )
        return row


class CheckedRuntime(RetainedAudit):
    def clear(self):
        for k in ["kv_cache", "kv_cache_saved", "input_ids_cache", "input_ids_cache_saved"]:
            setattr(self.bare, k, None)

    def s(self, state, nonce, role, index):
        s = seed([self.cfg["version"], self.ctx["id"], self.row["seed"], state, nonce, role, index])
        self.row["seeds"].append(
            dict(prefix=digest(state), nonce=nonce, role=role, index=index, seed=s)
        )
        return s

    def guard(self):
        if time.perf_counter() >= self.deadline:
            raise RuntimeError("online_wall_budget")
        if getattr(self.model.llm, "calls", 0) >= getattr(self.model.llm, "limit", float("inf")):
            raise RuntimeError("generation_token_budget")

    def check(self, state, role):
        self.guard()
        key = digest(state)
        if key in self.cache:
            self.row["cache_hits"] += 1
            self.row["check_uses"].append(dict(hash=key, role=role, cache_hit=True))
            self.last_check_index = self.cache[key]
            return self.row["checks"][self.last_check_index]["check"]
        if self.row["online_static_calls"] >= self.cfg["limits"]["online_static_calls"]:
            raise RuntimeError("online_static_budget")
        self.row["online_static_calls"] += 1
        self.phy.scip._cache.clear()
        t = time.perf_counter()
        e = dict(state=list(state), hash=key, role=role, known=False)
        self.last_check_index = len(self.row["checks"])
        self.row["checks"].append(e)
        obs = check(self.phy, state)
        obs["state"] = list(obs["state"])
        e.update(check=obs, known=bool(checked(obs)), seconds=time.perf_counter() - t)
        self.row["check_uses"].append(dict(hash=key, role=role, cache_hit=False))
        # Only definitive checks can be reused; unknown may be checked again later.
        if e["known"] or obs["status"] == "failed_geometry":
            self.cache[key] = self.last_check_index
        return obs


def cold_check(physics, state):
    physics.scip._cache.clear()
    return {"check": check(physics, state), "geometry": geometry(state)}


def audit_worker(connection):
    try:
        import torch

        torch.set_num_threads(1)
        physics = Physics(max_calls=10_000_000)
        connection.send({"ready": True})
        while (request := connection.recv()) is not None:
            start = time.perf_counter()
            try:
                result = cold_check(physics, request["state"])
            except Exception as error:
                result = {"error": repr(error)}
            connection.send(dict(result, seconds=time.perf_counter() - start))
    except (BrokenPipeError, EOFError):
        pass
    except Exception as error:
        connection.send({"error": repr(error)})
    finally:
        connection.close()


class NativeRuntime(CheckedRuntime):
    """One loaded generator and one separate, cold-cache audit process."""

    Guarded = Guarded
    prompt_for = staticmethod(prompt_for)

    def __init__(self, cfg):
        import torch
        from brickgpt.models.brickgpt import BrickGPT, BrickGPTConfig

        from . import legal_actions
        from .provenance import brickgpt_source, model_identity
        from .trajectory_policy import Preference

        self.cfg = cfg
        self.torch = torch
        self.geometry = legal_actions
        self.upstream = brickgpt_source()
        self.identity = model_identity()
        self.preference = Preference(cfg["preference"]) if cfg.get("preference") else None
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        start = time.perf_counter()
        self.model = BrickGPT(BrickGPTConfig(device=cfg["device"], max_regenerations=0))
        self.model_load_seconds = time.perf_counter() - start
        self.bare = self.model.llm
        self.phy = Physics(max_calls=10_000_000)
        ctx = multiprocessing.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=audit_worker, args=(child,))
        try:
            self.proc.start()
        except BaseException:
            self.conn.close()
            raise
        finally:
            child.close()
        try:
            response = self.conn.recv() if self.conn.poll(90) else {}
            if not response.get("ready"):
                raise RuntimeError(f"Native audit worker failed to start: {response}")
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            if self.proc.is_alive():
                try:
                    self.conn.send(None)
                except (BrokenPipeError, EOFError):
                    pass
                self.proc.join(15)
        finally:
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join()
            self.conn.close()
