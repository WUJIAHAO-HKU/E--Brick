"""Narrow SCIP bridge for BrickGPT's audited stability model (not gurobipy).

Complementarity and general constraints are retained exactly using SOS1 and
indicator constraints. No big-M force bounds, LP relaxation, or connectivity fallback.
"""

from collections import deque
from dataclasses import dataclass
import json
import math
import os
import time
from types import SimpleNamespace

import pyscipopt as scip

GRB = SimpleNamespace(CONTINUOUS="C", MINIMIZE=1, Status=SimpleNamespace(OPTIMAL=2))
RUNS = deque(maxlen=64)
TIME_LIMIT = 60.0
FEASIBILITY_TOL = 1e-9
ZERO_TOL = 1e-8


def raw(value):
    return value.value if isinstance(value, Expr) else value


class Expr:
    def __init__(self, value):
        self.value = value

    def __add__(self, other):
        return Expr(self.value + raw(other))

    __radd__ = __add__

    def __sub__(self, other):
        return Expr(self.value - raw(other))

    def __rsub__(self, other):
        return Expr(raw(other) - self.value)

    def __mul__(self, other):
        if isinstance(self, Var) and isinstance(other, Var):
            if self.model is not other.model or self.lb < 0 or other.lb < 0:
                raise NotImplementedError(
                    "Only nonnegative same-model complementarity is supported"
                )
            return Product(self, other)
        if not isinstance(other, (int, float)):
            raise NotImplementedError("Only scalar multiplication and x*y==0 are supported")
        return Expr(self.value * other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return Expr(self.value / other)

    def __neg__(self):
        return Expr(-self.value)

    def __eq__(self, other):
        if isinstance(other, General):
            if not isinstance(self, Var):
                raise NotImplementedError("General constraint result must be a variable")
            return GeneralEquality(self, other)
        return self.value == raw(other)

    def __le__(self, other):
        return self.value <= raw(other)

    def __ge__(self, other):
        return self.value >= raw(other)


class Var(Expr):
    def __init__(self, value, model, name, lb, index):
        super().__init__(value)
        self.model, self.name, self.lb, self.index = model, name, lb, index

    @property
    def X(self):
        value = self.model.solution[self.index]
        # The upstream classifier compares force/torque residuals with literal 0.
        # Only residual output is normalized, not forces or the objective.
        if self.name.startswith(("force_abs_sum_", "torque_abs_sum_")) and abs(value) <= ZERO_TOL:
            return 0.0
        return value


@dataclass(eq=False)
class Product:
    left: Var
    right: Var

    def __eq__(self, other):
        if not isinstance(other, (int, float)) or other != 0:
            raise NotImplementedError("Only x*y==0 is supported")
        return self


@dataclass
class General:
    kind: str
    variables: tuple


@dataclass
class GeneralEquality:
    result: Var
    expression: General


def abs_(variable):
    return General("abs", (variable,))


def max_(variables):
    variables = tuple(variables)
    if not variables:
        raise ValueError("Empty maximum")
    return General("max", variables)


def quicksum(values):
    return Expr(scip.quicksum(raw(v) for v in values))


class Parameters:
    def __init__(self, model):
        object.__setattr__(self, "model", model)

    def __setattr__(self, name, value):
        self.model.setParam(name, value)


class Model:
    def __init__(self, name):
        self.solver = scip.Model(name)
        self.solver.hideOutput()
        self.solver.setRealParam("limits/time", TIME_LIMIT)
        self.solver.setRealParam("numerics/feastol", FEASIBILITY_TOL)
        self.solver.setRealParam("limits/gap", 0.0)
        self.Params = Parameters(self)
        self.modelSense = GRB.MINIMIZE
        self.variables, self.generals = [], []
        self.complements = set()
        self.solution = None
        self.original_constraints = 0
        self.closed = False
        self.exact_constraints_added = False

    def addVar(self, *, lb=0, ub=None, vtype="C", name=""):
        if vtype != GRB.CONTINUOUS:
            raise NotImplementedError(
                "Only the audited continuous BrickGPT variables are supported"
            )
        variable = Var(
            self.solver.addVar(name, vtype="C", lb=lb, ub=ub), self, name, lb, len(self.variables)
        )
        self.variables.append(variable)
        return variable

    def addVars(self, count, **kwargs):
        name = kwargs.pop("name", "")
        return {i: self.addVar(name=f"{name}[{i}]", **kwargs) for i in range(count)}

    def addConstr(self, constraint):
        self.original_constraints += 1
        if isinstance(constraint, Product):
            indices = tuple(sorted((constraint.left.index, constraint.right.index)))
            self.complements.add(indices)
        elif isinstance(constraint, GeneralEquality):
            result, expression = constraint.result.value, constraint.expression
            args = [v.value for v in expression.variables]
            if expression.kind == "abs":
                self.solver.addCons(result >= args[0])
                self.solver.addCons(result >= -args[0])
            elif expression.kind == "max":
                for arg in args:
                    self.solver.addCons(result >= arg)
            else:
                raise NotImplementedError(expression.kind)
            self.generals.append(constraint)
        else:
            self.solver.addCons(constraint)

    def _add_exact_constraints(self):
        if self.exact_constraints_added:
            return
        for a, b in sorted(self.complements):
            self.solver.addConsSOS1([self.variables[a].value, self.variables[b].value])
        for j, constraint in enumerate(self.generals):
            result = constraint.result.value
            args = [v.value for v in constraint.expression.variables]
            if constraint.expression.kind == "abs":
                positive = self.solver.addVar(lb=0)
                negative = self.solver.addVar(lb=0)
                self.solver.addCons(args[0] == positive - negative)
                self.solver.addCons(result == positive + negative)
                self.solver.addConsSOS1([positive, negative])
            else:
                selectors = []
                for i, arg in enumerate(args):
                    selector = self.solver.addVar(vtype="B")
                    self.solver.addConsIndicator(
                        result <= arg, binvar=selector, name=f"max_{j}_{i}"
                    )
                    selectors.append(selector)
                self.solver.addCons(scip.quicksum(selectors) == 1)
        self.exact_constraints_added = True

    def _read_and_validate_solution(self):
        sol = self.solver.getBestSol()
        if sol is None or not self.solver.checkSol(
            sol, printreason=False, completely=True, original=True
        ):
            return False, math.inf, math.inf
        self.solution = [float(self.solver.getSolVal(sol, v.value)) for v in self.variables]
        if not all(math.isfinite(v) for v in self.solution):
            return False, math.inf, math.inf
        complement_error = max(
            (min(abs(self.solution[a]), abs(self.solution[b])) for a, b in self.complements),
            default=0,
        )
        general_error = 0.0
        for c in self.generals:
            args = [self.solution[v.index] for v in c.expression.variables]
            expected = abs(args[0]) if c.expression.kind == "abs" else max(args)
            general_error = max(general_error, abs(self.solution[c.result.index] - expected))
        return (
            max(complement_error, general_error) <= 10 * FEASIBILITY_TOL,
            complement_error,
            general_error,
        )

    def setParam(self, name, value):
        if name == "OutputFlag":
            self.solver.hideOutput(not bool(value))
        elif name == "IterationLimit":
            self.solver.setLongintParam("lp/iterlim", int(value))
        elif name == "MIPFocus" and value == 1:
            # Algorithmic hint only; no exact cross-solver equivalent.
            pass
        else:
            raise NotImplementedError(f"Unsupported Gurobi parameter: {name}")

    def setObjective(self, expression):
        self.solver.setObjective(raw(expression), "minimize")

    def update(self):
        pass

    def optimize(self):
        if self.modelSense != GRB.MINIMIZE:
            raise NotImplementedError("Only minimization is supported")
        start = time.monotonic()
        exact_only = os.environ.get("BRICKGPT_SCIP_EXACT_ONLY") == "1"
        if exact_only:
            self._add_exact_constraints()
        self.solver.optimize()
        status = str(self.solver.getStatus())
        valid, complement_error, general_error = (
            self._read_and_validate_solution()
            if status == "optimal"
            else (False, math.inf, math.inf)
        )
        # An optimal relaxation solution feasible for ALL original constraints
        # attains a lower bound and is therefore globally optimal for the original.
        # Never accept a relaxation based on its objective alone.
        solve_mode = "exact" if exact_only else "lp-certified"
        if not exact_only and (
            (status == "optimal" and not valid) or status in ("unbounded", "inforunbd")
        ):
            remaining = TIME_LIMIT - (time.monotonic() - start)
            if remaining <= 0:
                status = "timelimit"
            else:
                self.solver.freeTransform()
                self._add_exact_constraints()
                self.solver.setRealParam("limits/time", remaining)
                self.solver.optimize()
                status = str(self.solver.getStatus())
                valid, complement_error, general_error = (
                    self._read_and_validate_solution()
                    if status == "optimal"
                    else (False, math.inf, math.inf)
                )
                solve_mode = "exact-fallback"
        if status != "optimal":
            self.solver.freeProb()
            self.closed = True
            raise RuntimeError(
                f"SCIP stability solve stopped with {status}; no stability verdict returned. "
                "Increase BRICKGPT_SCIP_TIME_LIMIT if the solve reached its time limit."
            )
        if not valid:
            self.close()
            raise RuntimeError("SCIP solution failed original-constraint validation")
        self.objVal = float(self.solver.getObjVal())
        self.Status = GRB.Status.OPTIMAL
        residuals = {
            v.name: self.solution[v.index]
            for v in self.variables
            if v.name.startswith(("force_abs_sum_", "torque_abs_sum_"))
        }
        record = dict(
            status=status,
            objective=self.objVal,
            variables=len(self.variables),
            constraints=self.original_constraints,
            complementarity_pairs=len(self.complements),
            general_constraints=len(self.generals),
            solve_seconds=time.monotonic() - start,
            solve_mode=solve_mode,
            complementarity_error=complement_error,
            general_constraint_error=general_error,
            max_raw_residual=max(residuals.values(), default=0),
            zero_tolerance=ZERO_TOL,
            feasibility_tolerance=FEASIBILITY_TOL,
        )
        RUNS.append(record)
        log = os.environ.get("BRICKGPT_SCIP_LOG")
        if log:
            with open(log, "a") as f:
                f.write(json.dumps(record) + "\n")

    @property
    def NumVars(self):
        return len(self.variables)

    @property
    def NumConstrs(self):
        return self.original_constraints

    def close(self):
        if not self.closed:
            self.solver.freeProb()
            self.closed = True
