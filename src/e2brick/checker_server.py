"""JSONL transport for STABLE's isolated BrickGPT/SCIP checker."""

import contextlib
import json
import sys
import time


def main():
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import torch

        from .physics import Physics
        from .provenance import brickgpt_source
        from .runtime_support import cold_check

        torch.set_num_threads(1)
        brickgpt_source()
        physics = Physics(max_calls=10_000_000)

    print(json.dumps({"ready": True}), file=output, flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request is None:
            break
        start = time.perf_counter()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = cold_check(physics, request["state"])
        except Exception as error:
            result = {"error": repr(error)}
        print(
            json.dumps(dict(result, seconds=time.perf_counter() - start), allow_nan=False),
            file=output,
            flush=True,
        )


if __name__ == "__main__":
    main()
