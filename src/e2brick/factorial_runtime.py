"""Isolate demonstration order and program repair; do not change the shared executor."""

from .trajectory_runtime import Runtime as Parent
from .runtime_support import seed, digest


class Runtime(Parent):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.frozen_cfg = cfg

    def s(self, state, nonce, role, index):
        value = seed(
            [self.cfg["rng_namespace"], self.ctx["id"], self.row["seed"], state, nonce, role, index]
        )
        self.row["seeds"].append(
            dict(prefix=digest(state), nonce=nonce, role=role, index=index, seed=value)
        )
        return value

    def restoration(self, state, goal):
        return (
            super().restoration(state, goal) if self.arm_config["program_repair"] else state.copy()
        )

    def run(self, ctx, job):
        self.arm_config = self.frozen_cfg["arm_configs"][job["arm"]]
        self.cfg = dict(
            self.frozen_cfg,
            programs=self.frozen_cfg["program_variants"][self.arm_config["order"]],
            limits=dict(self.frozen_cfg["limits"]),
        )
        if not self.arm_config["reactive_repair"]:
            self.cfg["limits"]["max_rollbacks"] = 0
        row = super().run(ctx, job)
        row["intervention"] = dict(self.arm_config)
        row["program_field_hash"] = digest(self.cfg["programs"][ctx["id"]])
        self.cfg = self.frozen_cfg
        return row
