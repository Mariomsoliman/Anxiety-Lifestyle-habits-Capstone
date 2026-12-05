"""Setup for GMP_lifestyle_and_anxiety.ipynb, run by its first code cell with `%run -i gmp_setup.py`.

It holds the imports and project paths, the global seed,
the configuration (saved to results/config.json with its fingerprint), the SHA-256 check of the two data
files against PROVENANCE.md, the check of installed packages against requirements.txt, and the helpers
used everywhere (stable_hash, rng_for, save_result/load_result, cached, code_fingerprint), each tested.
The notebook stops here if a data file or a package version differs. See README.md.
"""
# ----------------------------------------------------------------------------------------------------
# Imports, project paths, the global seed and figure defaults
# ----------------------------------------------------------------------------------------------------
from __future__ import annotations

import hashlib
from importlib.metadata import version as package_version
import json
import pickle
import platform
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# The notebook only uses paths relative to the project folder.
ROOT = Path.cwd()
assert (ROOT / "gmp_setup.py").exists() and (ROOT / "data").is_dir(), (
    "Run this notebook from the project folder (the one that contains gmp_setup.py and data/)."
)

DATA_DIR    = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CACHE_DIR   = ROOT / "cache"
for folder in (RESULTS_DIR, FIGURES_DIR, CACHE_DIR):
    folder.mkdir(exist_ok=True)

ZIP_PATH  = DATA_DIR / "gmp_data_2026-09-28_17-28-57.csv.zip"
DICT_PATH = DATA_DIR / "Global_Mind_Data_Dictionary.xlsx"

SEED = 156
random.seed(SEED)       # Python's own generator (in case any library relies on it)
np.random.seed(SEED)    # NumPy's legacy global generator (same reason)

# Figure defaults used throughout: readable text, consistent size, no chart junk.
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "figure.figsize": (7, 4.2),
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})
print(f"Project folder: {ROOT.name!r}")

# ----------------------------------------------------------------------------------------------------
# Configuration: every tunable choice, fixed before analysis
# ----------------------------------------------------------------------------------------------------
CONFIG = {
    "seed": SEED,

    # §4 the development/test split (outcome-blind hash rule)
    "split_salt": "cs156-a2|",
    "reserved_percent": 20,                    # a group is reserved if (hash mod 100) < 20
    "conformal_calibration_range": [20, 40],   # development groups with hash mod 100 in [20, 40) (§16)
    "outer_folds": 5,
    "outer_repeats": 3,
    "inner_folds": 4,
    "bootstrap_draws": 2000,

    # definitions fixed before looking at any outcome
    "adequate_sleep_levels": ["All of the time", "Most of the time"],
    "poor_sleep_quality": [1, 2, 3],
    "good_sleep_quality": [7, 8, 9],
    "elevated_gad7_threshold": 10,             # §17.2: total of 10 or more
    "elevated_symptom_level": 2,               # §12: "More than half the days" or worse
    "gad7_band_edges": [0, 5, 10, 15, 22],     # bands 0–4, 5–9, 10–14, 15–21 (Spitzer et al., 2006; §3.3): §4 fold strata, §16, §17

    # sample-size grids for learning curves and label budgets
    "learning_curve_sizes": [100, 200, 400, 800, 1600, "full"],
    "label_budget_sizes": [100, 200, 400, 800, 1600, "full"],
    "label_budget_resamples": 20,

    # latent symptom classes (§14)
    "latent_class_K": [1, 2, 3, 4, 5],
    "latent_class_starts": 20,

    # sizes of null distributions
    "shuffled_wording_permutations": 200,      # §15
    "random_vector_draws": 1000,               # §13
    "mantel_permutations": 10_000,             # §13.1

    # transfer, screening and reporting
    "country_min_dev_records": 100,            # §17.3
    "decision_threshold_range": [0.05, 0.50],  # §17.2 decision curves
    "profile_min_records": 20,                 # §16
    "suppress_cells_below": 10,                # aggregate cells with fewer records are not shown

    # pretrained language models (§9, §13, §15)
    "glove_model": "glove-wiki-gigaword-300",
    "bert_model": "bert-base-uncased",
    "sbert_model": "sentence-transformers/all-mpnet-base-v2",
}

# ----------------------------------------------------------------------------------------------------
# Provenance check: recompute the data fingerprints and compare them with PROVENANCE.md
# ----------------------------------------------------------------------------------------------------
def sha256_of_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    # Read the file in 1 MB chunks so large files never need to fit in memory.
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()

# Check the function against the standard SHA-256 test vector (FIPS 180-2): SHA-256("abc").
_probe = CACHE_DIR / "_sha256_probe.txt"
_probe.write_bytes(b"abc")
assert sha256_of_file(_probe) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
_probe.unlink()

def fingerprints_recorded_in(provenance_file: Path) -> dict[str, str]:
    # Pull the two recorded fingerprints out of the PROVENANCE.md tables.
    text = provenance_file.read_text(encoding="utf-8")
    recorded = {}
    for row_label, key in [("ZIP SHA-256", "survey ZIP"), ("Local SHA-256", "data dictionary")]:
        match = re.search(rf"\|\s*{re.escape(row_label)}\s*\|\s*`([0-9a-f]{{64}})`", text)
        assert match, f"Could not find the '{row_label}' row in PROVENANCE.md"
        recorded[key] = match.group(1)
    return recorded

recorded_fingerprints = fingerprints_recorded_in(ROOT / "PROVENANCE.md")
files = {"survey ZIP": ZIP_PATH, "data dictionary": DICT_PATH}

provenance_rows = []
for key, path in files.items():
    observed = sha256_of_file(path)
    provenance_rows.append({
        "file": key, "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
        "sha256 (first 16)": observed[:16], "matches PROVENANCE.md": observed == recorded_fingerprints[key],
    })
    assert observed == recorded_fingerprints[key], f"The {key} differs from PROVENANCE.md, so stop and investigate."

provenance_table = pd.DataFrame(provenance_rows)
provenance_table

# ----------------------------------------------------------------------------------------------------
# Environment record, checked against requirements.txt
# ----------------------------------------------------------------------------------------------------
pinned = {}
for line in (ROOT / "requirements.txt").read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#"):
        name, version = line.split("==")
        pinned[name.lower()] = version

installed = {name: package_version(name) for name in pinned}
mismatches = {name: (pinned[name], installed[name]) for name in pinned if installed[name] != pinned[name]}
assert not mismatches, f"Installed versions differ from requirements.txt: {mismatches}"

environment = {
    "python": sys.version.split()[0],
    "implementation": platform.python_implementation(),
    "platform": platform.platform(),
    "packages": installed,
    "run_started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
pd.Series({"python": environment["python"], **installed}, name="version").to_frame()

# ----------------------------------------------------------------------------------------------------
# Helpers: stable hashing, per-analysis random streams, saved results, cache, code fingerprints (with tests)
# ----------------------------------------------------------------------------------------------------
def _to_jsonable(obj):
    # Make NumPy and pandas values JSON-friendly without changing their meaning.
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Cannot convert {type(obj).__name__} to JSON")

def stable_hash(obj) -> str:
    # SHA-256 of a canonical JSON encoding: sorted keys, no whitespace.
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_to_jsonable)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def rng_for(label: str) -> np.random.Generator:
    # Seed = (global seed, first 32 bits of the label's hash), so each analysis gets its own stream.
    return np.random.default_rng([SEED, int(stable_hash(label)[:8], 16)])

def save_result(name: str, obj) -> Path:
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, default=_to_jsonable) + "\n", encoding="utf-8")
    return path

def load_result(name: str):
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))

def cached(name: str, key, compute):
    # Return the cached value for (name, key) if it exists; otherwise compute it, store it, return it.
    path = CACHE_DIR / f"{name}__{stable_hash(key)[:16]}.pkl"
    if path.exists():
        with open(path, "rb") as handle:
            return pickle.load(handle)
    value = compute()
    with open(path, "wb") as handle:
        pickle.dump(value, handle)
    return value

def _code_signature(code) -> list:
    # Bytecode, names and constants. Nested code objects (comprehensions, lambdas) are described the same
    # way, recursively, so the signature never contains a memory address or a line number.
    constants = [_code_signature(c) if hasattr(c, "co_code") else repr(c) for c in code.co_consts]
    return [code.co_name, code.co_code.hex(), constants, list(code.co_names)]

def code_fingerprint(*functions) -> str:
    # Fingerprint of the functions' compiled code, so any edit to them invalidates cached results.
    return stable_hash([[f.__qualname__, _code_signature(f.__code__)] for f in functions])

# ---- tests -------------------------------------------------------------------------------
# stable_hash ignores key order but notices any change in content
assert stable_hash({"a": 1, "b": [1, 2]}) == stable_hash({"b": [1, 2], "a": 1})
assert stable_hash({"a": 1, "b": [1, 2]}) != stable_hash({"a": 1, "b": [2, 1]})

# rng_for: the same label always gives the same draws, and different labels give different draws
assert np.array_equal(rng_for("test").integers(0, 10**9, 5), rng_for("test").integers(0, 10**9, 5))
assert not np.array_equal(rng_for("test").integers(0, 10**9, 5), rng_for("other").integers(0, 10**9, 5))

# save_result / load_result round-trip, including NumPy types
_example = {"count": np.int64(7), "share": np.float64(0.25), "flags": np.array([True, False])}
save_result("_selftest", _example)
assert load_result("_selftest") == {"count": 7, "share": 0.25, "flags": [True, False]}
(RESULTS_DIR / "_selftest.json").unlink()

# cached: computes once, reuses on the second call, recomputes when the key changes
_calls = []
def _slow_square(x):
    _calls.append(x)
    return x * x
assert cached("_selftest", {"x": 3}, lambda: _slow_square(3)) == 9
assert cached("_selftest", {"x": 3}, lambda: _slow_square(3)) == 9
assert cached("_selftest", {"x": 4}, lambda: _slow_square(4)) == 16
assert _calls == [3, 4], _calls          # the second call with x=3 came from the cache
for leftover in CACHE_DIR.glob("_selftest__*.pkl"):
    leftover.unlink()

# code_fingerprint: two separately compiled copies of the same code agree; a one-character edit does not
_source = "def f(x):\n    return {k: int(v) for k, v in x.items()}\n"
_copy_1, _copy_2, _edited = {}, {}, {}
exec(_source, _copy_1)
exec(_source, _copy_2)
exec(_source.replace("int(v)", "str(v)"), _edited)
assert _copy_1["f"].__code__.co_consts[1] is not _copy_2["f"].__code__.co_consts[1]   # two distinct code objects
assert code_fingerprint(_copy_1["f"]) == code_fingerprint(_copy_2["f"])
assert code_fingerprint(_copy_1["f"]) != code_fingerprint(_edited["f"])

print("All helper tests passed.")

# ----------------------------------------------------------------------------------------------------
# Save the configuration, environment and provenance check to results/, and print the setup record
# ----------------------------------------------------------------------------------------------------
CONFIG_HASH = stable_hash(CONFIG)
save_result("config", {"config": CONFIG, "config_sha256": CONFIG_HASH})
save_result("environment", environment)
save_result("provenance_check", {"files": provenance_rows, "all_match": all(r["matches PROVENANCE.md"] for r in provenance_rows)})

# The setup record, printed from the saved files rather than typed by hand.
_prov, _env, _cfg = load_result("provenance_check"), load_result("environment"), load_result("config")
print(
    f"Data files match PROVENANCE.md: {_prov['all_match']} "
    f"({', '.join(r['file'] for r in _prov['files'])}).\n"
    f"Software: Python {_env['python']}, {len(_env['packages'])} pinned packages, all matching requirements.txt.\n"
    f"Settings: {len(_cfg['config'])} fixed choices saved to results/config.json "
    f"(fingerprint {_cfg['config_sha256'][:12]}...), global seed {_cfg['config']['seed']}."
)
