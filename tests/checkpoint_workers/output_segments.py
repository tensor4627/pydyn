"""Run one leg of a Cu/EMT job with table and trajectory output."""
from pathlib import Path
import sys

from pydyn.observers import TableLogger, TrajectoryWriter
from .stage1 import make_driver, run


def main(kind, leg, directory):
    driver = make_driver(kind, [])
    checkpoint = directory / "latest.npz"
    if leg in ("list", "attach"):
        driver.restore_checkpoint(checkpoint)

    log = TableLogger(directory / "md.tsv", {}, include_time=False)
    trajectory = TrajectoryWriter(directory / "atoms.xyz", interval=1)
    if leg == "attach":
        driver.attach(log)
        driver.attach(trajectory)
    elif kind == "fire":
        driver.observers.extend([log, trajectory])
    else:
        driver.observers.append(log)
        driver.observers.append(trajectory)
    if leg == "prefix":
        run(kind, driver, 3)
        driver.save_checkpoint(checkpoint)
    else:
        if leg == "before":
            driver.restore_checkpoint(checkpoint)
        run(kind, driver, 1)
        driver.step()
        run(kind, driver, 1)
    if kind == "nve":
        driver.finalize()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
