"""E²-Brick's shared chunk executor with transferred programs and suffix restoration."""

import time
import traceback

import numpy as np

from .geometry_eval import occupancy
from .physics import checked
from .runtime_support import NativeRuntime, ScoredCalls, digest
from .trajectory_policy import sequence_features


def array(coords):
    a = np.zeros((20, 20, 20), bool)
    a[tuple(np.array(coords).T)] = True
    return a


def coverage(state, goal):
    return int((occupancy(state) & goal).sum()) / max(1, int(goal.sum()))


def overlap(state, goal):
    a = occupancy(state)
    return int((a & goal).sum()) / max(1, int((a | goal).sum()))


class Runtime(NativeRuntime):
    def soft_decode(self, state, goal, seed, record):
        """Every native-legal action remains possible; goal is a finite logit bias."""
        import torch
        from brickgpt.data import Brick

        self.guard()
        torch.manual_seed(seed)
        self.clear()
        bs = self.geometry.BrickStructure.from_txt("\n".join(state))
        aa = self.geometry.legal_actions(bs)
        blocked = self.blocked.get(digest(state), set())
        if blocked:
            aa = np.array(
                [a for a in aa if f"{a[0]}x{a[1]} ({a[2]},{a[3]},{a[4]})" not in blocked], dtype=int
            ).reshape(-1, 5)
        record.update(
            policy="native_legal_soft_goal_bias",
            native_legal_actions=len(aa),
            eos_allowed=True,
            token_trace=[],
        )
        if not len(aa):
            return "EOS", None
        h, w, x, y, z = aa.T
        integ = np.pad(goal.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
        hit = integ[x + h, y + w, z] - integ[x, y + w, z] - integ[x + h, y, z] + integ[x, y, z]
        bias = 1.5 * hit / (h * w) + 0.5 * hit / 16 - 0.5 * ((z == 0) & (hit == 0))
        prompt = self.prompt_for(self.model, self.ctx["caption"], state)
        parts = []
        for field, col in [
            ("h", 0),
            ("literal", "x"),
            ("w", 1),
            ("literal", " ("),
            ("x", 2),
            ("literal", ","),
            ("y", 3),
            ("literal", ","),
            ("z", 4),
            ("literal", ")\n"),
        ]:
            values = [col] if field == "literal" else [str(int(v)) for v in np.unique(aa[:, col])]
            if field == "h":
                values.append(self.model.llm.tokenizer.eos_token)
            processors = self.model._build_allow_tokens_logits_processor(tuple(values))
            token_bias = {}
            if field != "literal":
                for v in values:
                    if v == self.model.llm.tokenizer.eos_token:
                        weight = 1.5 if coverage(state, goal) >= 0.94 else 0.0
                    else:
                        weight = float(bias[aa[:, col] == int(v)].max())
                    ids = self.model.llm.tokenizer.encode(v, add_special_tokens=False)
                    assert len(ids) == 1
                    token_bias[ids[0]] = weight

                def add_bias(input_ids, scores):
                    scores = scores.clone()
                    for tid, v in token_bias.items():
                        scores[:, tid] += v
                    return scores

                processors = type(processors)(list(processors) + [add_bias])
            token = self.model.llm(
                prompt,
                return_as_ids=True,
                max_new_tokens=1,
                temperature=0.6,
                top_k=None,
                top_p=None,
                logits_processor=processors,
            )[0]
            tid = int(token.item())
            value = self.model.llm.tokenizer.decode([tid])
            prompt = None
            record["token_trace"].append(dict(field=field, token_id=tid, decoded=value))
            if tid == self.model.llm.tokenizer.eos_token_id:
                return "EOS", None
            parts.append(value)
            if field != "literal":
                keep = aa[:, col] == int(value)
                aa = aa[keep]
                bias = bias[keep]
        action = Brick.from_txt("".join(parts)).to_txt().strip()
        assert self.geometry.native_valid(action, bs)
        return "PLACEMENT", action

    def propose(self, parent, goal, nonce, index, program=None, restore=None):
        origin = restore if restore is not None else parent
        st = origin.copy()
        result = dict(
            id=f"{nonce}:{index}",
            source="success_program" if program else "model",
            program_id=program["id"] if program else None,
            source_object_id=program.get("source_object_id") if program else None,
            parent=parent.copy(),
            restored_prefix=origin.copy(),
            state=st.copy(),
            steps=[],
            check_indices=[],
            failed=False,
            unknown=False,
            terminal=False,
            restored=len(parent) - len(origin),
            goal=program["goal"] if program else np.argwhere(goal).tolist(),
        )
        localgoal = array(program["goal"]) if program else goal
        order = None
        if program:
            order = np.full((20, 20, 20), 100000, int)
            order[localgoal] = program["order"]
        deadline = self.deadline
        inner_deadline = self.model.llm.inner.deadline
        self.deadline = min(deadline - 2, time.perf_counter() + 12)
        self.model.llm.inner.deadline = self.deadline
        try:
            for k in range(
                min(
                    8,
                    self.cfg["limits"]["max_new_placements"] - (len(st) - len(self.ctx["prefix"])),
                )
            ):
                self.guard()
                if program and coverage(st, localgoal) >= 0.995:
                    result["terminal"] = True
                    result["terminal_kind"] = "completed_success_program"
                    break
                if program:
                    bs = self.geometry.BrickStructure.from_txt("\n".join(st))
                    aa = self.geometry.legal_actions(bs)
                    ranked = []
                    blocked = self.blocked.setdefault(digest(st), set())
                    if len(aa):
                        h, w, x, y, z = aa.T
                        integ = np.pad(
                            localgoal.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0))
                        )
                        hit = (
                            integ[x + h, y + w, z]
                            - integ[x, y + w, z]
                            - integ[x + h, y, z]
                            + integ[x, y, z]
                        )
                        aa = aa[hit == h * w]
                    for h, w, x, y, z in aa:
                        region = localgoal[x : x + h, y : y + w, z]
                        if not region.all():
                            continue
                        action = f"{h}x{w} ({x},{y},{z})"
                        if action in blocked:
                            continue
                        ranks = order[x : x + h, y : y + w, z]
                        oldest = int(ranks.min())
                        ranked.append((oldest, -int(h * w), float(ranks.mean()), action))
                    ranked.sort()
                    action = None
                    for _, _, _, candidate in ranked[:16]:
                        self.guard()
                        ob = self.check(st + [candidate], "success_program_proposal")
                        result["check_indices"].append(self.last_check_index)
                        if checked(ob) and ob["status"] == "stable":
                            action = candidate
                            break
                        blocked.add(candidate)
                        result["steps"].append(
                            dict(
                                action=candidate,
                                accepted=False,
                                status=ob["status"],
                                check_index=self.last_check_index,
                            )
                        )
                    if action is None:
                        result["failed"] = any(
                            self.row["checks"][i]["known"]
                            and self.row["checks"][i]["check"]["status"] != "stable"
                            for i in result["check_indices"]
                        )
                        result["status"] = "PROGRAM_BLOCKED"
                        break
                    result["steps"].append(
                        dict(
                            action=action,
                            accepted=True,
                            check_index=self.last_check_index,
                            source_program=program["id"],
                        )
                    )
                else:
                    trace = {}
                    result["steps"].append(trace)
                    status, action = self.soft_decode(
                        st, goal, self.s(st, nonce, "macro_model", index * 8 + k), trace
                    )
                    trace.update(status=status, action=action)
                    if status == "EOS":
                        result["terminal"] = True
                        result["terminal_kind"] = "sampled_model_eos"
                        break
                    ob = self.check(st + [action], "model_macro_proposal")
                    result["check_indices"].append(self.last_check_index)
                    trace["check_index"] = self.last_check_index
                    if not checked(ob):
                        result["unknown"] = True
                        break
                    if ob["status"] != "stable":
                        self.blocked.setdefault(digest(st), set()).add(action)
                        result["failed"] = True
                        break
                    trace["accepted"] = True
                st.append(action)
                result["state"] = st.copy()
            else:
                result["status"] = "H8_CHECKED"
        except RuntimeError as e:
            if "budget" not in str(e):
                raise
            result.update(status="PROPOSAL_CENSORED", error=str(e))
        finally:
            self.deadline = deadline
            self.model.llm.inner.deadline = inner_deadline
        if program and coverage(st, localgoal) >= 0.995:
            result.update(terminal=True, terminal_kind="completed_success_program")
        result["state"] = st
        result["local_coverage"] = coverage(st, localgoal)
        return result

    def restoration(self, state, goal):
        initial = len(self.ctx["prefix"])
        a = occupancy(state)
        fixed = occupancy(self.ctx["prefix"])
        extra = (a & ~fixed) & ~goal
        if extra.sum() <= max(4, int((a & ~fixed).sum()) * 0.15):
            return state.copy()
        for k in range(initial, len(state)):
            if (occupancy([state[k]]) & ~goal).any():
                return state[:k]
        return state.copy()

    def run(self, ctx, job):
        self.ctx = ctx
        lim = self.cfg["limits"]
        start = time.perf_counter()
        self.deadline = start + lim["planning_seconds"]
        self.clear()
        self.cache = {}
        self.blocked = {}
        before = len(self.phy.checks)
        inner = self.Guarded(self.bare, lim["token_calls"])
        inner.deadline = self.deadline
        self.model.llm = ScoredCalls(inner)
        goal = array(self.cfg["goals"][ctx["id"]]["goal"])
        original = goal.copy()
        state = ctx["prefix"].copy()
        row = dict(
            **job,
            group=ctx["group"],
            root=ctx["root"],
            planning_status="RUNNING",
            checks=[],
            check_uses=[],
            decisions=[],
            rollbacks=[],
            seeds=[],
            online_static_calls=0,
            cache_hits=0,
            state=state.copy(),
            executions=[],
            prior_corrections=[],
            failed_edges=[],
            task_completion=None,
        )
        self.row = row
        frames = []
        visited = {digest(state)}
        programs = self.cfg["programs"][ctx["id"]] if job["arm"] != "no_experience" else []
        active = None
        try:
            for k in range(1, len(state) + 1):
                ob = self.check(state[:k], "initial_prefix")
                if not checked(ob) or ob["status"] != "stable":
                    row["planning_status"] = "INITIAL_NOT_VERIFIED_STABLE"
                    raise StopIteration
            for nonce in range(lim["max_decisions"]):
                self.guard()
                if len(state) - len(ctx["prefix"]) >= lim["max_new_placements"]:
                    row["planning_status"] = "PLACEMENT_CAP_CENSORED"
                    break
                decision = dict(
                    index=nonce, prefix=state.copy(), active_program=active, candidates=[]
                )
                row["decisions"].append(decision)
                pool = []
                # Complete-program proposals are actually generated before model fallback.
                ordered = sorted(
                    programs,
                    key=lambda p: (p["id"] != active, -p["retrieval"]["retrieval_score"], p["id"]),
                )
                for j, p in enumerate(ordered):
                    if self.deadline - time.perf_counter() < 4:
                        break
                    restore = self.restoration(state, array(p["goal"]))
                    candidate = self.propose(state, goal, nonce, j, program=p, restore=restore)
                    decision["candidates"].append(candidate)
                for j in range(1 if programs else 4):
                    if self.deadline - time.perf_counter() < 4:
                        break
                    candidate = self.propose(state, goal, nonce, 10 + j)
                    decision["candidates"].append(candidate)
                for c in decision["candidates"]:
                    if c["state"] == state and not c["terminal"]:
                        continue
                    if digest(c["state"]) in visited and not c["terminal"]:
                        continue
                    if len(c["state"]) <= len(c["restored_prefix"]) and not c["terminal"]:
                        continue
                    fv = sequence_features(state, c["state"], original, ctx["family"], c["failed"])
                    pg = self.preference.score(fv) if job["arm"] == "full_experience" else 0.0
                    gain = overlap(c["state"], goal) - overlap(state, goal)
                    base = 4 * gain - 0.02 * c["restored"] - 0.15 * float(c["failed"])
                    if c["terminal"]:
                        base += 0.25 if c["local_coverage"] >= 0.94 else -0.5
                    c.update(
                        features=fv, base_rank=base, preference_score=pg, rank=base + 0.15 * pg
                    )
                    pool.append(c)
                if not pool:
                    if frames and len(row["rollbacks"]) < lim["max_rollbacks"]:
                        prior = state.copy()
                        state = frames.pop()
                        self.clear()
                        self.cache.pop(digest(state), None)
                        ob = self.check(state, "reactive_macro_restoration")
                        assert checked(ob) and ob["status"] == "stable"
                        row["rollbacks"].append(
                            dict(
                                reason="no_checked_continuation",
                                from_state=prior,
                                to_state=state.copy(),
                                check_index=self.last_check_index,
                            )
                        )
                        continue
                    row["planning_status"] = "SEARCH_EXHAUSTED_CENSORED"
                    break
                pool.sort(key=lambda c: (-c["rank"], c["id"]))
                chosen = pool[0]
                decision["selected_id"] = chosen["id"]
                decision["preference_changed_choice"] = (
                    chosen["id"] != min(pool, key=lambda c: (-c["base_rank"], c["id"]))["id"]
                )
                old = state.copy()
                restore = chosen["restored_prefix"]
                assert old[: len(restore)] == restore
                if restore != old:
                    if len(row["rollbacks"]) >= lim["max_rollbacks"]:
                        row["planning_status"] = "ROLLBACK_CAP_CENSORED"
                        break
                    self.clear()
                    self.cache.pop(digest(restore), None)
                    ob = self.check(restore, "experience_program_restoration")
                    assert checked(ob) and ob["status"] == "stable"
                    state = restore.copy()
                    row["rollbacks"].append(
                        dict(
                            reason="successful_program_repair",
                            from_state=old,
                            to_state=restore.copy(),
                            program_id=chosen["program_id"],
                            check_index=self.last_check_index,
                        )
                    )
                    frames = [f for f in frames if len(f) <= len(state) and state[: len(f)] == f]
                frames.append(state.copy())
                for action in chosen["state"][len(state) :]:
                    new = state + [action]
                    self.cache.pop(digest(new), None)
                    ob = self.check(new, "macro_execute")
                    assert checked(ob) and ob["status"] == "stable"
                    row["executions"].append(
                        dict(
                            action=action,
                            prefix=state.copy(),
                            state=new.copy(),
                            source=chosen["source"],
                            program_id=chosen["program_id"],
                            source_object_id=chosen["source_object_id"],
                            outside_original_prior_voxels=int(
                                (occupancy([action]) & ~original).sum()
                            ),
                            check_index=self.last_check_index,
                        )
                    )
                    state = new
                    row["state"] = state.copy()
                visited.add(digest(state))
                if chosen["program_id"] and active != chosen["program_id"]:
                    row["prior_corrections"].append(
                        dict(
                            from_program=active,
                            to_program=chosen["program_id"],
                            state=state.copy(),
                            outside_previous_prior_voxels=int((occupancy(state) & ~goal).sum()),
                        )
                    )
                    active = chosen["program_id"]
                    goal = array(chosen["goal"])
                if chosen["terminal"]:
                    row.update(
                        planning_status="NATIVE_STABLE_EOS",
                        terminal_eos_forced=chosen["terminal_kind"] == "completed_success_program",
                        terminal_kind=chosen["terminal_kind"],
                    )
                    break
            else:
                row["planning_status"] = "DECISION_CAP_CENSORED"
        except StopIteration:
            pass
        except BaseException as e:
            row.update(
                planning_status=(
                    "INTERRUPTED"
                    if isinstance(e, KeyboardInterrupt)
                    else "BUDGET_CENSORED" if "budget" in str(e) else "UNKNOWN"
                ),
                error=repr(e),
                traceback=traceback.format_exc(),
            )
        row.update(
            state=state,
            planning_seconds=time.perf_counter() - start,
            token_calls=self.model.llm.calls,
            online_solver_calls=len(self.phy.checks) - before,
            online_unique_states=len({e["hash"] for e in row["checks"]}),
            new_placements=len(state) - len(ctx["prefix"]),
            protocol_sha256=self.cfg["protocol_sha256"],
        )
        return row
