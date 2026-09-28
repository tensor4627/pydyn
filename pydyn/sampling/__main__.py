"""Run the bundled pyGAS workflow and analysis CLI."""
from .entrypoints.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
