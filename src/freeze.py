"""Freeze-record utilities (revision R5).

Two hashes over the validation-stage selection files (results/frozen/sel_*):
  * bytes hash    - SHA-256 over the raw bytes of all files (what the original gate.json recorded);
  * decision hash - SHA-256 over every DECISION field (routes, masks, thresholds, tolerances, warm-start
                    and calibration arrays), excluding the purely informational validation COST values
                    (`costB`, and the cost element of `cascade_valB`/`conf_valB`). Those cost values are
                    logged for information only and change when the cost ledger is re-priced, while
                    no selection changes.
The pre-test record results/frozen_record/GATE_RECORD.json is written once, made read-only, and is never
rewritten by `select`; the test stage verifies the decision hash against it.
"""
import hashlib
import json
import os

INFO_KEYS = ("costB",)


def _project(obj):
    if isinstance(obj, dict):
        return {k: _project(v) for k, v in sorted(obj.items()) if k not in INFO_KEYS}
    if isinstance(obj, list):
        return [_project(v) for v in obj]
    return obj


def decision_view(sel):
    s = _project(sel)
    for k in ("cascade_valB", "conf_valB"):
        if k in s:
            s[k] = s[k][:1]  # keep validation loss, drop validation cost
    return s


def sel_files(frozen):
    return sorted(f for f in os.listdir(frozen) if f.startswith("sel_"))


def bytes_hash(frozen):
    h = hashlib.sha256()
    for f in sel_files(frozen):
        with open(os.path.join(frozen, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def decision_hash(frozen):
    h = hashlib.sha256()
    for f in sel_files(frozen):
        p = os.path.join(frozen, f)
        h.update(f.encode())
        if f.endswith(".json"):
            with open(p) as fh:
                h.update(json.dumps(decision_view(json.load(fh)), sort_keys=True).encode())
        else:
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()
