"""Exercise interruption and rollback at ordinary scheduled MD boundaries."""
import argparse
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import numpy as np
from ase.io import read

from pydyn.observers import TableLogger, TrajectoryWriter
from .stage1 import make_driver


class MomentumAdjustment:
    def __init__(self):
        self.calls = 0
        self.loads = 0

    def __call__(self, sim):
        self.calls += 1
        sim.state.p[:, 0] *= 1.0 - 0.01 * self.calls

    def state_dict(self, state, conditions):
        return {"calls": self.calls}

    def load_state_dict(self, payload, state, conditions):
        self.loads += 1
        self.calls = payload["calls"]


class MissingCheckpointState:
    def __init__(self):
        self.calls = 0

    def __call__(self, sim):
        self.calls += 1
        sim.state.p[:, 0] *= 1.0 - 0.01 * self.calls


def build(directory):
    driver = make_driver("nve", [])
    driver.observers = [
        TableLogger(directory / "md.tsv", {}, interval=3, include_time=False),
        TrajectoryWriter(directory / "atoms.xyz", interval=3),
    ]
    # The same scientific callback adjusts momentum at two independent cadences.
    adjust = MomentumAdjustment()
    driver.attach(adjust, interval=2)
    driver.attach(adjust, interval=4)
    driver.checkpoint_every(4, directory / "latest.npz")
    return driver, adjust


def check_missing_state(directory):
    driver = make_driver("nve", [])
    driver.attach(MissingCheckpointState(), interval=1)
    driver.run(1)
    path = directory / "missing.npz"
    try:
        driver.save_checkpoint(path)
    except TypeError as exc:
        assert "MissingCheckpointState" in str(exc) and "state_dict/load_state_dict" in str(exc)
    else:
        raise AssertionError("scientific callback without state export was accepted")
    assert not path.exists()


def samples(directory, suffix):
    log = directory / f"md{suffix}.tsv"
    trajectory = directory / f"atoms{suffix}.xyz"
    steps = [int(line) for line in log.read_text().splitlines()[1:]]
    frames = read(trajectory, ":")
    assert [frame.info["step"] for frame in frames] == steps
    return steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("leg", choices=("first", "restart"))
    args = parser.parse_args()
    directory = args.directory
    cp.random.seed(27)
    driver, adjust = build(directory)
    path = directory / "latest.npz"
    if args.leg == "first":
        driver.prepare()
        driver.run(4)
        assert adjust.calls == 3
        first = path.read_bytes()
        def disk_full(handle, **arrays):
            handle.write(b"partial archive")
            raise OSError("simulated out of disk space")
        with patch("numpy.savez_compressed", disk_full):
            try:
                driver.run(4)
            except OSError as exc:
                assert "disk space" in str(exc)
            else:
                raise AssertionError("expected periodic checkpoint write to fail")
        assert driver.step_count == 8
        assert path.read_bytes() == first
        assert not list(directory.glob(".latest.npz.*"))
        assert samples(directory, "") == [3, 6]
        assert adjust.calls == 6
        np.savez(directory / "eight.npz", r=cp.asnumpy(driver.state.r),
                 p=cp.asnumpy(driver.state.p), callback_calls=adjust.calls)
        check_missing_state(directory)
    else:
        original = [p.read_bytes() for p in (directory / "atoms.xyz", directory / "md.tsv")]
        driver.restore_checkpoint(path)
        assert driver.step_count == 4
        assert adjust.calls == 3 and adjust.loads == 1
        driver.prepare()
        driver.run(4)
        assert samples(directory, ".part001") == [6]
        assert [p.read_bytes() for p in (directory / "atoms.xyz", directory / "md.tsv")] == original
        with np.load(directory / "eight.npz", allow_pickle=False) as eight:
            assert adjust.calls == eight["callback_calls"]
            assert cp.asnumpy(driver.state.r).tobytes() == eight["r"].tobytes()
            assert cp.asnumpy(driver.state.p).tobytes() == eight["p"].tobytes()
    driver.finalize()


if __name__ == "__main__":
    main()
