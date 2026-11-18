"""STABLE point-cloud continuation in its separate inference environment."""

from pathlib import Path
import hashlib
import importlib.metadata
import json
import re
import select
import subprocess
import time
import traceback

from .provenance import environment


def checked(result):
    return bool(
        result.get("complete")
        and result.get("status") in ("stable", "unstable")
        and (result.get("solver") or {}).get("status") == "optimal"
        and result.get("scores")
    )


def annotate_audit(row, context):
    row["prefix_preserved"] = row["state"][: len(context["prefix"])] == context["prefix"]
    last = row["audit_records"][-1]["result"] if row.get("audit_records") else {}
    check = last.get("check", {})
    row["final_only_verified_stable"] = bool(
        checked(check)
        and check["status"] == "stable"
        and not last.get("geometry", {}).get("faults", True)
    )
    if (
        row.get("eos_observed")
        and row["final_path_independently_verified_stable"]
        and row["prefix_preserved"]
    ):
        row["status"] = "ALL_PREFIX_VERIFIED_STABLE_EOS"
    return row


class Checker:
    def __init__(self, python):
        self.proc = subprocess.Popen(
            [python, "-u", "-m", "e2brick.checker_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.receive(90).get("ready")

    def receive(self, timeout):
        assert select.select([self.proc.stdout], [], [], timeout)[0], "Checker timeout"
        raw = self.proc.stdout.readline()
        assert raw, "Checker exited"
        return json.loads(raw)

    def ask(self, state):
        self.proc.stdin.write(json.dumps(dict(state=state)) + "\n")
        self.proc.stdin.flush()
        return self.receive(120)

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write("null\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=20)


def is_valid(ans):
    q = ans.get("check", {})
    return bool(
        checked(q)
        and q.get("status") == "stable"
        and not ans.get("geometry", {}).get("faults", True)
    )


class Runtime:
    def __init__(self, cfg):
        import torch, transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.cfg = cfg
        self.torch = torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        assets = environment()["stable_assets"]
        model_path = Path(cfg["stable_model"])
        for name, record in assets["files"].items():
            path = model_path / name
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(8 * 1024**2), b""):
                    h.update(block)
            assert (
                path.stat().st_size == record["bytes"] and h.hexdigest() == record["sha256"]
            ), name
        start = time.perf_counter()
        path = str(model_path)
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - start
        from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

        self.identity = dict(
            checkpoint=assets,
            torch=torch.__version__,
            transformers=transformers.__version__,
            parameters=sum(p.numel() for p in self.model.parameters()),
            device=str(self.model.device),
            attention="sdpa",
            fast_linear_path=is_fast_path_available,
            model_load_seconds=self.load_seconds,
            packages={
                n: importlib.metadata.version(n)
                for n in ["flash-linear-attention", "fla-core", "causal-conv1d", "triton", "einops"]
            },
        )
        assert (
            is_fast_path_available
        ), "STABLE efficient kernels must be installed before comparison"
        self.checker = Checker(cfg["checker_python"])
        print("STABLE_READY", self.identity["parameters"], self.load_seconds, flush=True)

    def run(self, ctx, job):
        from transformers import StoppingCriteria, StoppingCriteriaList

        lim = self.cfg["limits"]
        start = time.perf_counter()
        deadline = start + lim["planning_seconds"]
        tok = self.tok
        row = dict(
            **job,
            group=ctx["group"],
            root=ctx["root"],
            state=ctx["prefix"].copy(),
            checks=[],
            check_uses=[],
            executions=[],
            rollbacks=[],
            decisions=[],
            seeds=[],
            online_static_calls=0,
            token_calls=0,
            planning_status="RUNNING",
            eos_observed=False,
            prefix_preserved=True,
            protocol_sha256=self.cfg["protocol_sha256"],
        )
        prefix = "\n".join(ctx["prefix"]) + "\n"
        raw = ""
        latest = [None]
        stop_reason = [None]
        counter = [0]

        def hook(module, inp):
            counter[0] += 1

        handle = None
        try:
            for k in range(1, len(ctx["prefix"]) + 1):
                ans = self.checker.ask(ctx["prefix"][:k])
                row["online_static_calls"] += 1
                row["checks"].append(
                    dict(
                        state=ctx["prefix"][:k],
                        role="initial_prefix",
                        known=bool(checked(ans.get("check", {}))),
                        check=ans.get("check", {}),
                    )
                )
                if not is_valid(ans):
                    row["planning_status"] = "INITIAL_NOT_VERIFIED_STABLE"
                    raise StopIteration
            goal = self.cfg["goals"][ctx["id"]]["goal"]
            points = ", ".join(f"({x},{y},{z})" for x, y, z in sorted(goal))
            instruction = (
                "Create a LEGO model of the input 3D point cloud. Format your response as a list of bricks: <brick dimensions> <brick position>, where the brick position is (x,y,z).\nAllowed brick dimensions are 2x4, 4x2, 2x6, 6x2, 1x2, 2x1, 1x4, 4x1, 1x6, 6x1, 1x8, 8x1, 1x1, 2x2.\nAll bricks are 1 unit tall.\n\n### Input Point Cloud:\n"
                + points
            )
            messages = [
                dict(role="system", content="You are a helpful assistant."),
                dict(role="user", content=instruction),
                dict(role="assistant", content=prefix),
            ]
            prompt = tok.apply_chat_template(
                messages, tokenize=False, continue_final_message=True, enable_thinking=False
            )
            if not prompt.endswith("\n"):
                prompt += "\n"
            inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(
                self.model.device
            )
            n = inputs.input_ids.shape[1]
            row.update(
                prompt=prompt,
                input_tokens=n,
                point_cloud_source="Frozen TRAIN-retrieved goal G0",
                goal_coordinates=goal,
            )
            complete_lines = [0]
            line_buffer = [""]

            class Stop(StoppingCriteria):
                def __call__(self, ids, scores, **kw):
                    latest[0] = ids[0, n:]
                    line_buffer[0] += tok.decode([int(ids[0, -1])], skip_special_tokens=True)
                    while "\n" in line_buffer[0]:
                        line, line_buffer[0] = line_buffer[0].split("\n", 1)
                        complete_lines[0] += int(line.strip().endswith(")"))
                    if time.perf_counter() >= deadline:
                        stop_reason[0] = "wall_budget"
                        return True
                    # Same completed-line criterion as the published parse_bricks adapter.
                    if (
                        complete_lines[0] + int(line_buffer[0].strip().endswith(")"))
                        >= lim["max_new_placements"]
                    ):
                        stop_reason[0] = "placement_cap"
                        return True
                    return False

            self.torch.manual_seed(job["seed"])
            handle = self.model.register_forward_pre_hook(hook)
            with self.torch.inference_mode():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=lim["token_calls"],
                    do_sample=False,
                    stopping_criteria=StoppingCriteriaList([Stop()]),
                    pad_token_id=tok.pad_token_id,
                )
            self.torch.cuda.synchronize()
            ids = out[0, n:]
            latest[0] = ids
            raw = tok.decode(ids, skip_special_tokens=True)
            eos_ids = self.model.generation_config.eos_token_id
            eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
            eos = bool(len(ids) and int(ids[-1]) in eos_ids)
            row.update(eos_observed=eos, generated_ids=ids.tolist(), stop_reason=stop_reason[0])
            row["planning_status"] = "RAW_EOS" if eos else "BUDGET_CENSORED"
        except StopIteration:
            pass
        except BaseException as ex:
            row.update(planning_status="UNKNOWN", error=repr(ex), traceback=traceback.format_exc())
        finally:
            if handle:
                handle.remove()
            if latest[0] is not None:
                raw = tok.decode(latest[0], skip_special_tokens=True)
                row["generated_ids"] = latest[0].tolist()
            # Published evaluate_models.py::parse_bricks keeps lines ending in ')'.
            # Retain the complete raw stream and every ignored line; do not remove invalid
            # completed placements, repair geometry, or use an evaluation reference.
            lines = (prefix + raw).splitlines()
            state = [x.strip() for x in lines if x.strip().endswith(")")]
            ignored = [
                dict(line=i, text=x)
                for i, x in enumerate(lines)
                if x.strip() and not x.strip().endswith(")")
            ]
            syntax = bool(state) and all(
                re.fullmatch(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)", x) for x in state
            )
            row.update(
                raw_continuation=raw,
                raw_assembly=prefix + raw,
                state=state,
                ignored_nonbrick_lines=ignored,
                official_parser="evaluate_models.py::parse_bricks line selection, native Brick.from_txt syntax; no invalid completed placement removed",
                native_syntax_valid=syntax,
                token_calls=counter[0],
                generated_tokens=len(row.get("generated_ids", [])),
                planning_seconds=time.perf_counter() - start,
                new_placements=len(state) - len(ctx["prefix"]),
            )
        return row

    def audit(self, row, ctx):
        start = time.perf_counter()
        records = []
        flags = []
        mismatches = []
        for k in range(1, len(row["state"]) + 1):
            assert time.perf_counter() - start < self.cfg["limits"]["audit_seconds"], "audit budget"
            state = row["state"][:k]
            ans = self.checker.ask(state)
            records.append(dict(kind="native", state=state, result=ans))
            flags.append(is_valid(ans))
            for e in row["checks"]:
                if e["state"] != state or not e["known"]:
                    continue
                old = e["check"]
                new = ans.get("check", {})
                same = bool(
                    checked(new)
                    and old["status"] == new["status"]
                    and len(old.get("scores", [])) == len(new.get("scores", []))
                    and all(
                        abs(a - b) < 1e-6
                        for a, b in zip(old.get("scores", []), new.get("scores", []))
                    )
                )
                e["audit_verified"] = same
                if not same:
                    mismatches.append(dict(state=state, kind="initial_prefix_native_disagreement"))
        row.update(
            audit_records=records,
            audit_disagreements=mismatches,
            audit_status="COMPLETE",
            audit_scope="Cold native replay of every retained output prefix; no generation feedback",
            audit_static_calls=len(records),
            final_path_independently_verified_stable=bool(flags) and all(flags),
            status=row["planning_status"],
            audit_seconds=time.perf_counter() - start,
        )
        row["seconds"] = row["planning_seconds"] + row["audit_seconds"]
        row["static_calls"] = row["online_static_calls"] + row["audit_static_calls"]
        return annotate_audit(row, ctx)

    def close(self):
        self.checker.close()
