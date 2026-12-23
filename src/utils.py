import fcntl
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import yaml


class SkipWith(Exception):
    pass


@contextmanager
def skip_run(flag, f):
    """To skip a block of code.

    Parameters
    ----------
    flag : str
        skip or run.

    Returns
    -------
    None

    """

    @contextmanager
    def check_active():
        deactivated = ["skip"]
        p = ColorPrint()  # printing options
        if flag in deactivated:
            p.print_skip("{:>12}  {:>2}  {:>12}".format("Skipping the block", "|", f))
            raise SkipWith()
        else:
            p.print_run("{:>12}  {:>3}  {:>12}".format("Running the block", "|", f))
            yield

    try:
        yield check_active
    except SkipWith:
        pass


class ColorPrint:
    @staticmethod
    def print_skip(message, end="\n"):
        sys.stderr.write("\x1b[88m" + message.strip() + "\x1b[0m" + end)

    @staticmethod
    def print_run(message, end="\n"):
        sys.stdout.write("\x1b[1;32m" + message.strip() + "\x1b[0m" + end)

    @staticmethod
    def print_warn(message, end="\n"):
        sys.stderr.write("\x1b[1;33m" + message.strip() + "\x1b[0m" + end)


def load_config(config_dir: str) -> dict:
    """Merge every YAML file in config_dir into one config; a key in two files is an error."""
    config = {}
    for path in sorted(Path(config_dir).glob("*.yaml")):
        with path.open() as config_file:
            section = yaml.safe_load(config_file)
        repeated = set(section) & set(config)
        if repeated:
            raise ValueError(f"{path.name} repeats keys from another config file: {sorted(repeated)}")
        config.update(section)
    return config


def save_results(path: str, key: str, results: dict) -> None:
    """Store results under key ('a/b' nests) in the stage's JSON file; other sections are kept.

    The read-update-write is done under a file lock, so parallel runs can share one file.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as results_file:
        fcntl.flock(results_file, fcntl.LOCK_EX)
        results_file.seek(0)
        text = results_file.read()
        stored = json.loads(text) if text else {}
        section, *parents = reversed(key.split("/"))
        node = stored
        for name in reversed(parents):
            node = node.setdefault(name, {})
        node[section] = results
        results_file.seek(0)
        results_file.truncate()
        results_file.write(json.dumps(stored, indent=1))


MODES = ("images", "data", "watch")
MANIFEST = "data_info.json"


def collection_mode(options: dict) -> str:
    """Return the collection mode from a collect block, rejecting an unknown one."""
    mode = options["collection_mode"]
    if mode not in MODES:
        raise ValueError(f"Expected collection_mode in {MODES}")
    return mode


def create_run(output: Path, info: dict) -> None:
    """Open output for a new run, refusing to write into a collected dataset."""
    if (output / MANIFEST).exists():
        raise FileExistsError(f"{output} already holds a collection")
    output.mkdir(parents=True, exist_ok=True)
    write_manifest(output, info)


def write_manifest(output: Path, info: dict) -> None:
    """Rewrite the manifest via a temp file, so a crash keeps the last good copy."""
    temp = output / "data_info.tmp"
    temp.write_text(json.dumps(info, indent=2, allow_nan=False))
    temp.replace(output / MANIFEST)
