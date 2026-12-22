#!/usr/bin/env python3
"""Export per-layer SNR from a Hailo HAR to JSON for ModelVisio's Verify -> Diagnose.

Run this where the Hailo Dataflow Compiler (hailo_sdk_client) is installed,
after the layer noise analysis has been stored in the HAR:

    hailo analyze-noise model_quantized.har --data-path calib_set.npy
    python scripts/hailo-noise-export.py model_quantized.har -o model_snr.json

Then drop model_snr.json on Verify -> Diagnose. The output format is:

    {"tool": "hailo-analyze-noise", "har": ..., "dfc_version": ..., "model": ...,
     "layers": [{"name": "<hailo layer name>", "snr_db": <float>}, ...]}

which packages/core/src/diagnose/importers.ts (parseLayerJson) reads.

ASSUMPTIONS (the DFC Python API is not public in detail and could not be run
where this script was written; check them against your DFC version):
  1. `ClientRunner(har=path)` loads a HAR (documented DFC usage).
  2. After `hailo analyze-noise` (or `runner.analyze_noise(...)`), the per-layer
     noise results are kept in the HAR's parameter statistics, readable with
     `runner.get_params_statistics()`, as a mapping of string keys to arrays.
  3. Keys holding SNR contain "snr" (case-insensitive), and the layer name is
     the key prefix before the first "/layer_noise_analysis" or
     "/noise_analysis" segment (otherwise everything before the last "/").
  4. Values are already in dB, as the Hailo profiler shows them. Use --linear
     if your keys hold a linear power ratio instead (converted with 10*log10).
If assumption 2 or 3 does not hold, run with --list-keys to see what the HAR
holds and pass --key-regex with a pattern whose first group is the layer name.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import OrderedDict


def load_stats(har_path: str):
    try:
        from hailo_sdk_client import ClientRunner  # type: ignore
    except ImportError:
        sys.exit("hailo_sdk_client not found: run this inside the Hailo DFC environment (Hailo AI Software Suite).")
    runner = ClientRunner(har=har_path)
    getter = getattr(runner, "get_params_statistics", None)
    if getter is None:
        sys.exit("This DFC version has no ClientRunner.get_params_statistics(); see the ASSUMPTIONS in this script.")
    stats = getter()
    if stats is None:
        sys.exit("The HAR holds no statistics. Run `hailo analyze-noise` on it first.")
    version = None
    try:
        import hailo_sdk_client  # type: ignore
        version = getattr(hailo_sdk_client, "__version__", None)
    except Exception:  # noqa: BLE001 - version is optional metadata
        pass
    model = getattr(runner, "model_name", None)
    return stats, version, model


def stat_items(stats):
    """(key, value) pairs from a dict-like or an object with .items()/.keys()."""
    if hasattr(stats, "items"):
        return list(stats.items())
    if hasattr(stats, "keys"):
        return [(k, stats[k]) for k in stats.keys()]
    sys.exit(f"Unexpected statistics type: {type(stats).__name__}")


def to_float(value) -> float | None:
    """Scalar from a number, a numpy array (mean of its elements) or a list."""
    try:
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            flat = []
            stack = list(value)
            while stack:
                v = stack.pop()
                if isinstance(v, (list, tuple)):
                    stack.extend(v)
                else:
                    flat.append(float(v))
            finite = [v for v in flat if math.isfinite(v)]
            return sum(finite) / len(finite) if finite else None
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


DEFAULT_LAYER = re.compile(r"^(.*?)/(?:layer_)?noise_analysis/.*snr", re.IGNORECASE)


def layer_of(key: str, pattern: re.Pattern | None) -> str | None:
    if pattern is not None:
        m = pattern.search(key)
        return m.group(1) if m else None
    if "snr" not in key.lower():
        return None
    m = DEFAULT_LAYER.search(key)
    if m:
        return m.group(1)
    return key.rsplit("/", 1)[0] if "/" in key else key


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("har", help="HAR after `hailo analyze-noise`")
    ap.add_argument("-o", "--out", help="output JSON (default: stdout)")
    ap.add_argument("--key-regex", help="regex over statistics keys; group 1 = layer name")
    ap.add_argument("--linear", action="store_true", help="values are linear power ratios; convert to dB")
    ap.add_argument("--list-keys", action="store_true", help="print the statistics keys and exit")
    args = ap.parse_args()

    stats, version, model = load_stats(args.har)
    items = stat_items(stats)
    if args.list_keys:
        for k, _ in items:
            print(k)
        return

    pattern = re.compile(args.key_regex) if args.key_regex else None
    snr: "OrderedDict[str, float]" = OrderedDict()  # network order as stored
    for key, value in items:
        name = layer_of(str(key), pattern)
        if not name:
            continue
        v = to_float(value)
        if v is None:
            continue
        if args.linear:
            if v <= 0:
                continue
            v = 10 * math.log10(v)
        # several SNR keys per layer (e.g. per output): keep the worst
        snr[name] = min(v, snr[name]) if name in snr else v

    if not snr:
        sys.exit("No SNR values found. Run `hailo analyze-noise` first, or check --list-keys and pass --key-regex.")

    doc = OrderedDict(
        tool="hailo-analyze-noise",
        exporter="scripts/hailo-noise-export.py",
        har=args.har,
        model=model,
        dfc_version=version,
        layers=[{"name": n, "snr_db": round(v, 3)} for n, v in snr.items()],
    )
    doc = OrderedDict((k, v) for k, v in doc.items() if v is not None)
    text = json.dumps(doc, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"Wrote {len(snr)} layers to {args.out}", file=sys.stderr)
    else:
        print(text)


if __name__ == "__main__":
    main()
