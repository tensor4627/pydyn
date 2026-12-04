"""Import a pinned pyGAS main tree, with deterministic namespace relocation.

Reads Git blobs, never the source working tree. Existing locally modified files
are rejected before any writes. Use --check to verify the recorded import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "pydyn/bias/upstream.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def relocate(text, path="", *, commit=None):
    text = text.replace("pydyn.sampling", "pydyn.bias").replace("pydyn/sampling", "pydyn/bias")
    # Includes imports embedded in generated Python source and skill templates.
    text = re.sub(r"\bfrom (base|tools|entrypoints)(?=[. ])",
                  r"from pydyn.bias.\1", text)
    text = re.sub(r"(?m)^import base\s*$", "import pydyn.bias.base as base", text)
    text = text.replace("from tests.", "from pydyn.bias.upstream_tests.")
    text = text.replace('"entrypoints.cli"', '"pydyn.bias.entrypoints.cli"')
    for variable in ("ROOT", "REPO_ROOT", "repo_root"):
        insertion = f"sys.path.insert(0, str({variable}))"
        replacement = f'sys.path.insert(0, str({variable}.parents[1] if {variable}.name == "bias" and {variable}.parent.name == "pydyn" else {variable}))'
        text = text.replace(insertion, replacement)
    if path.startswith("tests/"):
        text = text.replace('ROOT / "agents"', 'ROOT.parents[1] / "agents"')
    if path.startswith("agents/") and path.endswith(".md"):
        text = text.replace("`base/`, `entrypoints/`, and `pyproject.toml`", "`pydyn/bias/`, `agents/skills/`, and `pyproject.toml`")
        text = text.replace("GPUMD `GPU-Sampling` branch", "GPUMD `GPU-Sampling-dev` branch")
        for command in ("gui", "reweight", "opes-reweight", "opes-flooding"):
            text = text.replace("pygas " + command, "pydyn-sampling " + command)
        if path == "agents/skills/pygas-workflow/SKILL.md":
            text = text.replace("## Select the route", "## Native PyDyn execution\n\nFor native PyDyn CV testing, biased MD or restart, follow the sibling\n`pydyn-sampling` skill. Python models need no manual export; GAScfg/run.in\nclosure below applies to GPUMD deployment, not native execution. The bundled\nalgorithms and the model/analysis skills remain shared across both engines.\n\n## Select the route")
    if commit is not None and (path == "README.md" or path.startswith("manual/")):
        guide = f"https://gitlab.com/tensor4627/pygas/-/blob/{commit}/manual/DEVELOPER_GUIDE_CN.md"
        for link in ("manual/DEVELOPER_GUIDE_CN.md", "DEVELOPER_GUIDE_CN.md"):
            text = text.replace("](" + link + ")", "](" + guide + ")")
    return text


def destination(path):
    # This upstream developer guide also archives personal environment and
    # validation records. Keep a pinned source link, not that internal evidence.
    if path == "manual/DEVELOPER_GUIDE_CN.md":
        return None
    parts = Path(path).parts
    if "__pycache__" in parts or path.endswith((".pyc", ".pyo")):
        return None
    if parts[0] in ("base", "entrypoints", "tools"):
        return "pydyn/bias/" + path
    if parts[0] == "tests":
        return "pydyn/bias/upstream_tests/" + path[len("tests/"):]
    if path.startswith("agents/skills/"):
        return path
    if parts[0] == "manual" or path in ("README.md", "GPU-MetaD_Manual_CN.md", "GPU-MetaD_Manual_EN.md"):
        return "pydyn/bias/upstream_docs/" + path
    if parts[0].upper().startswith(("LICENSE", "COPYING", "NOTICE")):
        return "pydyn/bias/upstream_docs/" + path
    return None


def check(manifest):
    errors = []
    for row in manifest["files"]:
        path = ROOT / row["destination"]
        if not path.is_file() or sha(path.read_bytes()) != row["imported_sha256"]:
            errors.append(row["destination"])
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--ref", default="main")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else None
    if old:
        errors = check(old)
        if errors:
            raise SystemExit("Local import changes require review before sync:\n" + "\n".join(errors))
    if args.check:
        if old is None:
            raise SystemExit("No upstream manifest")
        print(f"Verified {len(old['files'])} imported files from {old['commit']}")
        return
    if args.source is None:
        parser.error("--source is required for import")
    source = args.source.resolve()
    def git(*arguments):
        return subprocess.check_output(["git", "-c", f"safe.directory={source.as_posix()}",
                                        "-C", str(source), *arguments])
    commit = git("rev-parse", args.ref + "^{commit}").decode().strip()
    paths = git("ls-tree", "-r", "--name-only", commit).decode().splitlines()
    old_paths = {row["destination"] for row in old["files"]} if old else set()
    pending, rows = {}, []
    for path in paths:
        target = destination(path)
        if target is None:
            continue
        blob = git("show", f"{commit}:{path}")
        data = relocate(blob.decode("utf-8"), path, commit=commit).encode("utf-8")
        output = ROOT / target
        if output.exists() and target not in old_paths and output.read_bytes() != data:
            raise SystemExit(f"Refusing to overwrite unowned file: {target}")
        pending[target] = data
        rows.append({"source": path, "destination": target,
                     "source_sha256": sha(blob), "imported_sha256": sha(data)})
        if path.startswith("agents/skills/"):
            # Installed GUI handoffs need these resources without a Git checkout.
            resource = "pydyn/bias/" + path
            output = ROOT / resource
            if output.exists() and resource not in old_paths and output.read_bytes() != data:
                raise SystemExit(f"Refusing to overwrite unowned file: {resource}")
            pending[resource] = data
            rows.append({"source": path, "destination": resource,
                         "source_sha256": sha(blob), "imported_sha256": sha(data)})
    removed = old_paths - pending.keys()
    reviewed = {row["destination"] for row in old["files"]
                if row["source"] == "manual/DEVELOPER_GUIDE_CN.md"} if old else set()
    unexpected_removed = removed - reviewed
    if unexpected_removed:
        raise SystemExit("Upstream removed files; review deletions explicitly:\n" + "\n".join(sorted(unexpected_removed)))
    # check(old) above verified ownership/content. No unowned files are removed.
    for target in removed & reviewed:
        output = (ROOT / target).resolve()
        if ROOT.resolve() not in output.parents:
            raise SystemExit("Excluded import is outside the repository")
        output.unlink()
    for target, data in pending.items():
        output = ROOT / target
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
    manifest = {"repository": "https://gitlab.com/tensor4627/pygas.git",
                "ref": args.ref, "commit": commit, "relocation_version": 3,
                "excluded": ["generated caches", "egg-info", "source/gpumd binary", "editor settings", "uncommitted files", "machine-specific developer validation archive"],
                "files": rows}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Imported {len(rows)} files from pyGAS {args.ref}@{commit}")


if __name__ == "__main__":
    main()
