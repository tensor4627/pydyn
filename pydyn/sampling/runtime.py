"""Engine-independent, explicit-state runtime for deployed pyGAS artifacts.

The executable stays immutable. evaluate() is speculative; only commit() advances
history. Disk files are written only by committed events, never by force queries.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import copy
import io
import json
from pathlib import Path

import torch

from .base.artifact import ArtifactRunner, OPES_STATE_NAMES, OPES_OUTPUTS, initial_opes_state_from_manifest


class _InMemoryRunner:
    """Compile a private model copy in memory; no temporary model files."""
    backend = "torchscript"
    manifest = None

    def __init__(self, model, device):
        self.device = torch.device(device)
        private = copy.deepcopy(model).to(self.device).double().eval()
        self.model = torch.jit.script(private)
        buffer = io.BytesIO()
        torch.jit.save(self.model, buffer)
        self.digest = hashlib.sha256(buffer.getvalue()).hexdigest()

    def __call__(self, inputs):
        return self.model(dict(inputs))


@dataclass(frozen=True)
class SamplingConfig:
    mode: str
    atomic_numbers: tuple[int, ...]
    cv_size: int
    neighbor_rc: float
    max_neighbors: int
    history_capacity: int = 2
    deposit_interval: int | None = None
    kernel_capacity: int = 2
    log_interval: int = 1

    def __post_init__(self):
        object.__setattr__(self, "atomic_numbers", tuple(self.atomic_numbers))
        if self.mode not in ("cvonly", "static", "metad", "wtmetad", "opes"):
            raise ValueError("mode must be cvonly/static/metad/wtmetad/opes")
        if not self.atomic_numbers or any(type(z) is not int or z <= 0 for z in self.atomic_numbers):
            raise ValueError("explicit ordered atomic_numbers are required")
        for key in ("cv_size", "max_neighbors", "history_capacity", "kernel_capacity", "log_interval"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not 0 < self.neighbor_rc < float("inf"):
            raise ValueError("neighbor_rc must be finite and positive")
        if self.mode in ("metad", "wtmetad"):
            if type(self.deposit_interval) is not int or self.deposit_interval <= 0:
                raise ValueError("MetaD requires an explicit positive deposit_interval")
        elif self.deposit_interval is not None:
            raise ValueError("deposit_interval applies only to MetaD/WTMetaD; OPES owns its pace")

    @property
    def route(self):
        return self.mode if self.mode in ("cvonly", "opes") else "bias"


@dataclass(frozen=True)
class BiasEvaluation:
    owner: object
    revision: int
    step: int
    values: dict[str, torch.Tensor]


def _check_finite_outputs(values):
    """Bounded CUDA output checks; retain every validation and error name."""
    items = list(values.items())
    if not items:
        return
    first = items[0][1]
    if (type(first) is torch.Tensor and first.device.type == "cuda"
            and all(type(value) is torch.Tensor and value.device == first.device
                    for _, value in items)):
        # Bound extra storage to 1 MiB. Packing removes repeated pointwise
        # launches/reductions for the usual four small FP64 result tensors.
        if (all(value.dtype == torch.float64 and value.is_contiguous()
                for _, value in items)
                and sum(value.numel() for _, value in items) <= 131072):
            packed = torch.cat([value.reshape(-1) for _, value in items])
            if bool(torch.isfinite(packed).all()):
                return
            # Recheck the original tensors only on failure to locate the first
            # bad field. Do not change error order or retain a validity token.
            for name, value in items:
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"nonfinite bias output: {name}")
            return
        flags = torch.stack([torch.isfinite(value).all() for _, value in items])
        # One bulk host read, including error cases. Do not cache validity:
        # callers may mutate evaluation tensors before commit.
        checks = flags.cpu().tolist()
        for (name, _), finite in zip(items, checks):
            if not finite:
                raise ValueError(f"nonfinite bias output: {name}")
        return
    for name, value in items:
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"nonfinite bias output: {name}")


def _clone(values, device=None):
    return {key: value.detach().to(device=device or value.device).clone()
            for key, value in values.items()}


class BiasRuntime:
    """One independent trajectory; model/backend changes require explicit reload."""

    def __init__(self, artifact, config: SamplingConfig, *, device="cuda", log_dir=None):
        self.config = config
        self.runner = (_InMemoryRunner(artifact, device) if isinstance(artifact, torch.nn.Module)
                       else ArtifactRunner(artifact, device=device))
        self.device = self.runner.device
        self.neighbor_protocol = getattr(getattr(self.runner, 'model', None), 'neighbor_protocol', 'pairs_v1')
        if self.neighbor_protocol not in ('pairs_v1', 'masked_pairs_v1'):
            raise ValueError('Unknown sampling neighbor protocol')
        if self.neighbor_protocol == 'masked_pairs_v1' and config.mode != 'static':
            raise ValueError('masked_pairs_v1 currently requires static sampling')
        self.last_step = -1
        self.revision = 0
        self._owner = object()
        self.current: dict[str, torch.Tensor] = {}
        self.model_calls = 0
        self.log_dir = Path(log_dir) if log_dir is not None else None
        if self.log_dir is not None:
            for name in ("GASCVlog.txt", "GASCVsteps.txt", "GASGaussian.txt", "OPES_COLVAR", "OPES_KERNELS"):
                if (self.log_dir / name).exists():
                    raise FileExistsError("Use a fresh log directory for each run/restart segment")
        manifest = self.runner.manifest
        if manifest:
            scientific = manifest.get("scientific", {})
            if ("atomic_numbers" in scientific and
                    tuple(scientific["atomic_numbers"]) != config.atomic_numbers):
                raise ValueError("manifest atom order/species mismatch")
            if scientific.get("sampling_mode", config.mode) != config.mode:
                raise ValueError("manifest sampling mode mismatch")
            expected = {"route": config.route, "n_atoms": len(config.atomic_numbers),
                        "cv_size": config.cv_size, "max_neighbors": config.max_neighbors,
                        "neighbor_rc": config.neighbor_rc}
            if config.route != "opes":
                expected["max_cv_nums"] = config.history_capacity
            else:
                expected["opes_kernel_capacity"] = config.kernel_capacity
            for key, value in expected.items():
                if manifest.get(key) != value:
                    raise ValueError(f"manifest {key}={manifest.get(key)!r}, runtime requests {value!r}")
            if self.runner.backend == "torchscript":
                entry = manifest["artifacts"]["torchscript"]
                if hashlib.sha256(self.runner.path.read_bytes()).hexdigest() != entry["sha256"]:
                    raise ValueError("TorchScript artifact hash mismatch")
            # Shared identity across sibling .pt/.pt2, independent of deployment choice/path.
            identity = {"artifacts": {key: item["sha256"] for key, item in manifest["artifacts"].items()},
                        "scientific": manifest["scientific"], "abi_version": manifest["abi_version"]}
        elif isinstance(self.runner, _InMemoryRunner):
            identity = {"native_model_sha256": self.runner.digest}
        else:
            identity = {"legacy_pt_sha256": hashlib.sha256(self.runner.path.read_bytes()).hexdigest()}
        identity["runtime_config"] = asdict(config)
        self.fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if config.mode == "opes":
            if manifest:
                self.state = initial_opes_state_from_manifest(
                    manifest, config.kernel_capacity, device=self.device, dtype=torch.float64)
            else:
                self.state = _clone(self.runner.model.initialize_state(config.kernel_capacity), self.device)
        else:
            self.state = {
                "cv_traj": torch.zeros((config.history_capacity, config.cv_size), dtype=torch.float64, device=self.device),
                "bias_traj": torch.zeros(config.history_capacity, dtype=torch.float64, device=self.device),
                "saved_cv_nums": torch.zeros((), dtype=torch.int32, device=self.device),
            }
        self._initial = _clone(self.state)

    def _deposits(self, step):
        return (self.config.mode in ("metad", "wtmetad") and step > 0
                and step % self.config.deposit_interval == 0)

    def _validate_state(self, state):
        if set(state) != set(self._initial):
            raise ValueError("sampling state keys differ")
        for name, ref in self._initial.items():
            value = state[name]
            if value.shape != ref.shape or value.dtype != ref.dtype:
                raise ValueError(f"invalid state shape/dtype: {name}")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"nonfinite sampling state: {name}")
        if self.config.mode == "opes":
            if not torch.equal(state["opes_state_metadata"], self._initial["opes_state_metadata"]):
                raise ValueError("OPES scientific metadata mismatch")
            scalars = state["opes_state_scalars"]
            nker = float(scalars[0].item())
            if nker != int(nker) or not 0 <= nker <= self.config.kernel_capacity or scalars[13].item() != 1:
                raise ValueError("invalid OPES kernel count/state version")
            if scalars[12].item() != 0:
                raise OverflowError("OPES kernel capacity exhausted; preserve the last complete checkpoint")
        elif not 0 <= int(state["saved_cv_nums"].item()) <= self.config.history_capacity:
            raise ValueError("history count exceeds capacity")

    def _validate_values(self, values):
        required = {"cv_now": (self.config.cv_size,), "bias": (),
                    "forces": (len(self.config.atomic_numbers), 3), "virial": (9,)}
        for name, shape in required.items():
            if name not in values or tuple(values[name].shape) != shape:
                raise ValueError(f"invalid bias output {name}: expected {shape}")
            value = values[name]
            if value.dtype != torch.float64 or value.device != self.state[next(iter(self.state))].device:
                raise ValueError(f"invalid bias output dtype/device: {name}")
        _check_finite_outputs(values)

    def evaluate(self, positions, cell, side_array, *, step=None):
        """Evaluate against committed state without advancing it (also for probes)."""
        return self._evaluate(positions, cell, side_array, step=step, check_inputs=True)

    def _evaluate_prevalidated(self, positions, cell, side_array, *, step=None):
        """Private engine bridge: inputs just checked by its built-in service.

        Not a public trust switch. Callers of evaluate always receive full checks.
        Shape/device and all history/output validation remain mandatory here.
        """
        return self._evaluate(positions, cell, side_array, step=step, check_inputs=False)

    def _evaluate(self, positions, cell, side_array, *, step, check_inputs, pair_mask=None, pair_count=None):
        step = self.last_step + 1 if step is None else step
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        for value, shape in ((positions, (len(self.config.atomic_numbers), 3)), (cell, (3, 3))):
            if tuple(value.shape) != shape or value.dtype != torch.float64:
                raise ValueError("geometry must have declared shape and float64 dtype")
            if value.device != self.state[next(iter(self.state))].device or (check_inputs and not bool(torch.isfinite(value).all())):
                raise ValueError("geometry device/nonfinite mismatch")
        if side_array.dtype != torch.int64 or side_array.ndim != 2 or side_array.shape[1] != 2:
            raise ValueError("side_array must be int64[E,2]")
        if side_array.device != positions.device:
            raise ValueError("neighbor device mismatch")
        n_atoms = len(self.config.atomic_numbers)
        if check_inputs and side_array.numel() and (side_array.min().item() < 0 or side_array.max().item() >= n_atoms):
            raise ValueError("neighbor index out of bounds")
        if side_array.shape[0] > n_atoms * self.config.max_neighbors:
            raise OverflowError("edge capacity exceeded")
        if self._deposits(step) and self.state["saved_cv_nums"].item() >= self.config.history_capacity:
            raise OverflowError("MetaD history capacity exhausted; no hills were discarded")
        inputs = dict(self.state)
        if self.neighbor_protocol == 'masked_pairs_v1':
            capacity = n_atoms*self.config.max_neighbors
            if (side_array.shape != (capacity, 2) or pair_mask is None or pair_count is None
                    or pair_mask.shape != (capacity,) or pair_mask.dtype != torch.bool
                    or pair_count.shape != () or pair_count.dtype != torch.int64
                    or pair_mask.device != positions.device or pair_count.device != positions.device):
                raise ValueError('Invalid masked_pairs_v1 packet')
            if check_inputs:
                expected = torch.arange(capacity, device=positions.device) < pair_count
                if not bool((pair_count >= 0) & (pair_count <= capacity)) or not torch.equal(expected, pair_mask):
                    raise ValueError('Masked pair count/prefix mismatch')
            inputs.update(pair_mask=pair_mask, pair_count=pair_count)
        elif pair_mask is not None or pair_count is not None:
            raise ValueError('Legacy model does not accept masked pairs')
        if check_inputs and side_array.numel() and torch.bincount(side_array[:, 0] if pair_mask is None else side_array[pair_mask, 0], minlength=n_atoms).max().item() > self.config.max_neighbors:
            raise OverflowError("per-atom neighbor capacity exceeded")
        inputs.update(positions=positions.contiguous(), cell=cell.contiguous(), side_array=side_array.contiguous())
        if self.config.mode == "opes":
            inputs["opes_step"] = torch.tensor(step, dtype=torch.int64, device=positions.device)
        if self.runner.backend == "torchscript":
            # Profiling-driven JIT fusion may change last-bit rounding after a
            # few calls; a newly loaded restart otherwise follows a different
            # numerical path. Keep .pt as the stable reference execution path.
            # This context does not change the exported file or the AOTI route.
            with torch.jit.optimized_execution(False):
                raw = self.runner(inputs)
        else:
            raw = self.runner(inputs)
        self.model_calls += 1
        names = ("cv_now", "bias", "forces", "virial")
        if self.config.mode == "opes":
            # TorchScript returns the input dictionary too (including opes_step),
            # whereas AOTI returns only its explicit output ABI. Store identical
            # output keys for both backends, never incidental input fields.
            names = OPES_OUTPUTS
        values = _clone({key: raw[key] for key in names})
        self._validate_values(values)
        if self.config.mode == "opes":
            self._validate_state({key: values[key] for key in OPES_STATE_NAMES})
        return BiasEvaluation(self._owner, self.revision, step, values)

    def evaluate_masked(self, positions, cell, pairs, mask, count, *, step=None):
        return self._evaluate(positions, cell, pairs, step=step, check_inputs=True,
                              pair_mask=mask, pair_count=count)

    def _evaluate_masked_prevalidated(self, positions, cell, pairs, mask, count, *, step=None):
        return self._evaluate(positions, cell, pairs, step=step, check_inputs=False,
                              pair_mask=mask, pair_count=count)

    def commit(self, evaluation: BiasEvaluation):
        if evaluation.owner is not self._owner or evaluation.revision != self.revision:
            raise ValueError("stale, duplicate, or foreign sampling evaluation")
        if evaluation.step != self.last_step + 1:
            raise ValueError("sampling steps must be committed exactly once, consecutively")
        values = evaluation.values
        self._validate_values(values)
        if self.config.mode == "opes":
            candidate = {key: values[key] for key in OPES_STATE_NAMES}
            self._validate_state(candidate)
            self.state = _clone(candidate)
        elif self._deposits(evaluation.step):
            count = int(self.state["saved_cv_nums"].item())
            if count >= self.config.history_capacity:
                raise OverflowError("MetaD history capacity exhausted")
            self.state["cv_traj"][count].copy_(values["cv_now"])
            self.state["bias_traj"][count].copy_(values["bias"])
            self.state["saved_cv_nums"].fill_(count + 1)
        self.current = _clone({key: value for key, value in values.items() if key not in OPES_STATE_NAMES})
        self.last_step = evaluation.step
        self.revision += 1
        self._write_logs(values)

    def state_dict(self):
        return {"schema": "pygas-runtime-v1", "fingerprint": self.fingerprint,
                "last_step": self.last_step, "revision": self.revision,
                "neighbor_protocol": self.neighbor_protocol,
                "state": _clone(self.state, "cpu"), "current": _clone(self.current, "cpu")}

    def load_state_dict(self, payload):
        if payload.get("neighbor_protocol", "pairs_v1") != self.neighbor_protocol:
            raise ValueError("checkpoint neighbor protocol mismatch")
        if payload.get("schema") != "pygas-runtime-v1" or payload.get("fingerprint") != self.fingerprint:
            raise ValueError("runtime checkpoint/model/configuration mismatch")
        state = _clone(payload["state"], self.device)
        self._validate_state(state)
        last_step, revision = payload["last_step"], payload["revision"]
        if type(last_step) is not int or last_step < -1 or type(revision) is not int or revision != last_step + 1:
            raise ValueError("invalid checkpoint step/revision")
        current = _clone(payload["current"], self.device)
        if last_step >= 0:
            self._validate_values(current)
        elif current:
            raise ValueError("uninitialized checkpoint cannot contain force results")
        self.state, self.current = state, current
        self.last_step, self.revision = last_step, revision
        self._owner = object()  # Invalidate outstanding evaluations, including pre-restore ones.

    def _append(self, name, row, fields=None):
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / name
        header = not path.exists()
        with path.open("a", encoding="utf-8") as handle:
            if header and fields:
                handle.write("#! FIELDS " + " ".join(fields) + "\n")
            handle.write(" ".join(format(float(value), ".17g") for value in row) + "\n")

    def _write_logs(self, values):
        if self.log_dir is None:
            return
        step = self.last_step
        cv = values["cv_now"].cpu().tolist()
        bias = values["bias"].item()
        mean_force = values["forces"].norm(dim=1).mean().item()
        cv_names = [f"cv{i}" for i in range(self.config.cv_size)]
        if self.config.mode == "opes":
            diagnostics = ("extra_bias", "rct", "zed", "neff", "nker", "work", "excluded",
                           "deposited", "merge_count", "logweight", "probability")
            if step % self.config.log_interval == 0:
                self._append("OPES_COLVAR", [step, bias, *cv, mean_force,
                    *(values["opes_" + key].item() for key in diagnostics), values["status"].item()],
                    ["step", "bias", *cv_names, "mean_bias_force", *diagnostics, "status"])
            if values["opes_deposited"].item():
                self._append("OPES_KERNELS", [step, *cv, *values["opes_last_sigma"].cpu().tolist(),
                    values["opes_last_height"].item(), values["opes_logweight"].item(),
                    values["opes_merge_count"].item(), values["opes_nker"].item()],
                    ["step", *cv_names, *(f"sigma{i}" for i in range(self.config.cv_size)),
                     "height", "logweight", "merge_count", "nker"])
        else:
            if step % self.config.log_interval == 0:
                # Preserve the legacy GASCVlog numeric columns for analysis tools.
                # Explicit restart-aware steps belong in a companion file.
                self._append("GASCVlog.txt", [bias, *cv, mean_force],
                             ["bias", *cv_names, "mean_bias_force"])
                self._append("GASCVsteps.txt", [step], ["step"])
            if self._deposits(step):
                self._append("GASGaussian.txt", [bias, *cv])
