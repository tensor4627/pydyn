"""Isotropic H–He NPT with resident HotPP Flash and complete-step restart."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import signal
import time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="restore OUTDIR/latest.npz")
    parser.add_argument("--model", type=Path, help="trusted eager HotPP torch.save model")
    parser.add_argument("--structure", type=Path, help="periodic H–He structure, e.g. POSCAR_6400")
    parser.add_argument("--temperature-K", "--temperature", dest="temperature", type=float)
    parser.add_argument("--pressure-GPa", "--pressure-gpa", dest="pressure", type=float,
                        help="target pressure in GPa, positive for compression")
    parser.add_argument("--equil-steps", type=int, help="initial steps excluded from production")
    parser.add_argument("--stop-after-equil", action="store_true",
                        help="checkpoint at the end of equilibration and wait for a separate --resume")
    parser.add_argument("--production-steps", type=int, help="total production target across all jobs")
    parser.add_argument("--dt-fs", type=float, help="default 0.1 fs")
    parser.add_argument("--t-tau-ps", type=float, help="thermostat time, default 0.1 ps")
    parser.add_argument("--p-tau-ps", type=float, help="barostat time, default 1 ps")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--skin", type=float, help="Verlet skin in Angstrom, default 0.5")
    parser.add_argument("--edge-capacity", type=int, help="fixed total directed edge slots")
    parser.add_argument("--log-every", type=int, help="default 200 steps")
    parser.add_argument("--traj-every", type=int, help="default 1000 production steps")
    parser.add_argument("--checkpoint-every", type=int, help="default 5000 global steps")
    parser.add_argument("--max-steps", type=int, help="limit just this invocation, then checkpoint")
    parser.add_argument("--compensated", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--inline-radial", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    defaults = dict(dt_fs=0.1, t_tau_ps=0.1, p_tau_ps=1., seed=1234, skin=0.5,
                    log_every=200, traj_every=1000, checkpoint_every=5000,
                    compensated=True, inline_radial=True)
    if args.resume:
        if not (args.outdir / "latest.npz").is_file():
            parser.error("No complete latest.npz in --outdir")
        saved = json.loads((args.outdir / "config.json").read_text(encoding="utf8"))
        for name, value in saved.items():
            if name in ("model", "structure"):
                value = Path(value)
            override = getattr(args, name)
            if override is None:
                setattr(args, name, value)
            elif name in ("equil_steps", "production_steps"):
                if override < value:
                    parser.error(f"{name} can only be extended")
                if name == "equil_steps" and override > value:
                    from pydyn.checkpoint import read_checkpoint_frame
                    if read_checkpoint_frame(args.outdir / "latest.npz").step > value:
                        parser.error("Cannot change equilibration after production has started")
            elif name not in ("model", "structure", "edge_capacity") and override != value:
                parser.error(f"Resume requires the original {name}")
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if any(getattr(args, name) is None for name in
           ("model", "structure", "temperature", "pressure", "equil_steps", "production_steps")):
        parser.error("Supply --model --structure --temperature-K --pressure-GPa --equil-steps --production-steps")
    for name in ("temperature", "dt_fs", "t_tau_ps", "p_tau_ps", "production_steps",
                 "log_every", "traj_every", "checkpoint_every", "edge_capacity", "max_steps"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{name} must be positive and finite")
    if not math.isfinite(args.pressure) or not math.isfinite(args.skin) or args.skin < 0:
        parser.error("Use a finite pressure and finite nonnegative skin")
    if args.equil_steps < 0 or not 0 <= args.seed < 2**32:
        parser.error("Use nonnegative equilibration steps and a uint32 seed")
    if args.stop_after_equil and args.equil_steps == 0:
        parser.error("--stop-after-equil requires positive --equil-steps")
    args.model = args.model.resolve(strict=True)
    args.structure = args.structure.resolve(strict=True)
    return args


def next_step(step, args, stop):
    """Keep output cadence independent of job boundaries and short final chunks."""
    eq = args.equil_steps
    origin = 0 if step < eq else eq
    targets = [stop, step + 500, step + args.checkpoint_every - step % args.checkpoint_every,
               step + args.log_every - (step - origin) % args.log_every]
    if step < eq:
        targets.append(eq)
    else:
        targets.append(step + args.traj_every - (step - eq) % args.traj_every)
    return min(targets)


def build(args):
    import cupy as cp
    import numpy as np
    import torch
    from ase.io import read
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.context import SimulationContext, TargetStress
    from pydyn.dynamics import BarostatConfig, MTTKNPT, MaxwellBoltzmannDistribution, Simulation
    from pydyn.forces import ForceEvaluator, OptimizedMiaoForceModel
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.neighbors import SharedNeighborList
    from pydyn.state import State

    atoms = read(args.structure)
    if set(atoms.numbers) != {1, 2} or not atoms.pbc.all() or atoms.constraints:
        raise ValueError("Expected fully periodic H and He without fixed sites or ASE constraints")
    if (not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all()
            or np.linalg.det(atoms.cell.array) <= 0):
        raise ValueError("Expected finite coordinates and a right-handed cell")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp.random.seed(args.seed)
    state = State().from_atoms(atoms)
    physical = OptimizedMiaoForceModel(
        None, model_file=args.model, backend="flash", compensated=args.compensated,
        radial_table="inline" if args.inline_radial else False,
        runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL),
        resident_edge_capacity=args.edge_capacity,
    )
    SharedNeighborList.bind({"physical": physical}, skin=args.skin)
    evaluator = ForceEvaluator.from_model(physical)
    context = SimulationContext(
        target_temp=args.temperature, constraints=[RemoveCOMMomentum()],
        target_stress=TargetStress.constant(dict.fromkeys("xyz", args.pressure), unit="GPa"),
    )
    ensemble = MTTKNPT(args.t_tau_ps, BarostatConfig.iso(args.p_tau_ps), evaluator)
    sim = Simulation(state, context, args.dt_fs / 1000.,
                     [MaxwellBoltzmannDistribution(args.temperature)], ensemble)
    if args.resume:
        sim.restore_checkpoint(args.outdir / "latest.npz")
    report = sim.prepare(backend="device")
    if (report["execution_type"] != "resident" or
            "HotPP flash CUDA Graph" not in report["native_fragments"]):
        raise RuntimeError(f"HotPP Flash resident required. Preparation report: {report}")
    return sim, physical, report


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def run(args, stopping):
    import cupy as cp
    import torch
    from ase.io import write
    from pydyn.checkpoint import read_checkpoint_frame
    from pydyn.forces.properties import POTENTIAL_ENERGY

    out = args.outdir
    checkpoint = out / "latest.npz"
    print("Preparing HotPP Flash resident NPT...", flush=True)
    sim, physical, report = build(args)
    start = sim.step_count
    eq = args.equil_steps
    total = eq + args.production_steps
    target = eq if args.stop_after_equil else total
    if start >= target:
        print(f"Already at step {start}. The requested target is {target}.")
        sim.finalize()
        return
    stop = target if args.max_steps is None else min(target, start + args.max_steps)
    part = out / f"part-{time.time_ns()}"
    part.mkdir()
    config = {k: v for k, v in vars(args).items()
              if k not in ("outdir", "resume", "max_steps", "stop_after_equil")}
    write_json(out / "config.json", config)
    write_json(part / "run.json", dict(
        config=config, start_step=start, requested_stop=stop, atoms=sim.state.N,
        model_sha256=physical.checkpoint_identity()["weights"]["artifact_sha256"],
        structure_sha256=hashlib.sha256(args.structure.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cupy=cp.__version__,
        execution=report["execution_type"], fragments=report["native_fragments"],
        edge_capacity=report["resident_edge_capacity"], fused_layers=physical.runtime.fused_layers,
    ))
    print(f"resident | {sim.state.N} atoms | {args.temperature:g} K | {args.pressure:g} GPa | "
          f"dt={args.dt_fs:g} fs | steps {start} -> {stop} / {total} | "
          f"edge capacity={report['resident_edge_capacity']}", flush=True)
    state = sim.state
    mass = float(state.m.sum())
    begin = time.monotonic()
    try:
        with (part / "thermo.csv").open("x", newline="", encoding="utf8") as handle:
            log = csv.writer(handle)
            log.writerow(("step", "phase", "production_step", "time_ps", "temperature_K",
                          "pressure_GPa", "volume_A3", "density_g_cm3", "potential_eV",
                          "kinetic_eV", "total_eV", "extended_energy_eV"))
            while sim.step_count < stop:
                end = next_step(sim.step_count, args, stop)
                sim.run(end - sim.step_count)
                prod = max(0, end - eq)
                phase = "production" if prod else "equilibration"
                determinant = float(cp.linalg.det(state.box))
                if (not math.isfinite(determinant) or determinant <= 0 or
                        not bool(cp.isfinite(state.p).all() & cp.isfinite(state.r).all())):
                    raise FloatingPointError(f"Invalid momenta or cell at step {end}")
                if end in (eq, stop) or (prod or end) % args.log_every == 0 or stopping:
                    temp = float(sim.conditions.get_temperature(state))
                    pressure = sim.ensemble.get_pressure(state, sim.conditions)
                    volume = float(state.volume)
                    ep = float(sim.ensemble.force_evaluator.compute(
                        state, sim.conditions, [POTENTIAL_ENERGY])[POTENTIAL_ENERGY])
                    ek = float(state.kinetic_energy)
                    extended = sim.ensemble.get_conserved_energy(state, sim.conditions)
                    values = (temp, pressure, volume, mass * 1.66053906660 / volume, ep, ek, ep + ek, extended)
                    if not all(math.isfinite(x) for x in values):
                        raise FloatingPointError(f"Nonfinite thermodynamics at step {end}")
                    log.writerow((end, phase, prod, sim.time, *values))
                    handle.flush()
                    print(f"{end} {phase} T={temp:.1f} K P={pressure:.3f} GPa "
                          f"V={volume:.3f} A^3 rho={values[3]:.5f} g/cm^3", flush=True)
                if prod and (prod % args.traj_every == 0 or end == total):
                    frame = state.to_atoms()
                    frame.info.update(step=end, production_step=prod, time_ps=sim.time)
                    write(part / "production.extxyz", frame, format="extxyz", append=True)
                if end in (eq, stop) or end % args.checkpoint_every == 0 or stopping:
                    sim.save_checkpoint(checkpoint)
                    if end == eq:
                        sim.save_checkpoint(part / "equil-end.npz")
                    if stopping:
                        break
        final = read_checkpoint_frame(checkpoint)
        atoms = final.to_atoms()
        atoms.info.update(step=final.step, time_ps=sim.time)
        write(part / "last.extxyz", atoms, format="extxyz")
        status = "complete" if final.step == total else "paused"
        write_json(part / "status.json", dict(status=status, step=final.step, signal=stopping,
                                              elapsed_s=time.monotonic() - begin))
        print(f"{status} at step {final.step}, checkpoint {checkpoint}", flush=True)
    finally:
        sim.finalize()


def main():
    args = options()
    try:
        import fcntl
    except ImportError:
        raise SystemExit("Run resident HotPP Flash with a Linux or WSL CUDA environment.") from None
    if not args.resume:
        args.outdir.mkdir(parents=True, exist_ok=False)
    stopping = []

    def request_stop(signum, frame):
        stopping.append(signal.Signals(signum).name)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)
    with (args.outdir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, stopping)


if __name__ == "__main__":
    main()
