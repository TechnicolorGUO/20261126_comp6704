import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as temp:
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(Path(path).read_bytes())


def write_lines(path, rows):
    with atomic(path) as temp, temp.open("w") as out:
        for row in rows:
            out.write(canonical(row) + "\n")


def lines(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def git_version():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


@dataclass
class Experiment:
    spec: dict
    art: Path
    config: Path

    @classmethod
    def load(cls, config="configs/experiment.yaml", artifacts=None):
        path = Path(config).resolve()
        spec = yaml.safe_load(path.read_text())
        root = Path(artifacts or os.environ.get("PREFOPT_ARTIFACTS") or spec["artifacts"]).resolve()
        return cls(spec, root, path)

    @property
    def model(self):
        return Path(os.environ.get("PREFOPT_MODEL", self.spec["model"]["path"]))

    @property
    def raw(self):
        return Path(os.environ.get("PREFOPT_RAW", self.spec["dataset"]["path"]))

    @property
    def data(self):
        return self.art / "data"

    def manifest(self):
        return read(self.data / "manifest.json")
