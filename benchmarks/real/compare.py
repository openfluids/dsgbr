"""DSGBR against ranked ``scipy.signal.find_peaks`` on real bearing envelopes.

Run with::

    uv run --extra tests python -m benchmarks.real.compare

Compare the same number of peaks on the same spectrum. Rank SciPy peaks
by raw-power prominence without consulting the target frequencies.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
from scipy.signal import find_peaks

from benchmarks.real.cwru import (
    CASES,
    SKF_6205_DE,
    Case,
    envelope_spectrum,
    harmonic_recall,
    load_drive_end,
)
from dsgbr import dsgbr_detector


def evaluate(case: Case, *, case_info: dict[str, object] | None = None) -> dict[str, object]:
    """Detect on one recording and score both detectors against geometry."""
    signal, shaft_hz = load_drive_end(case)
    # Keep segment duration and bin spacing fixed across acquisition rates.
    fs = case.sample_rate_hz
    freqs, power = envelope_spectrum(signal, fs=fs, nperseg=round(32768 * fs / 12_000))

    detected = dsgbr_detector(freqs, power, case_info=case_info)
    peaks = detected[0]

    idx, props = find_peaks(power, prominence=(None, None))
    order = np.argsort(-props["prominences"], kind="stable")
    scipy_peaks = freqs[idx[order[: peaks.size]]]
    fault_hz = SKF_6205_DE[case.fault] * shaft_hz if case.fault else 0.0
    n_targets = min(8, int(freqs[-1] / fault_hz)) if case.fault else 0
    row: dict[str, object] = {
        "tag": case.tag,
        "description": case.description,
        "shaft_hz": shaft_hz,
        "n_peaks": int(peaks.size),
        "shaft_recall": harmonic_recall(peaks, shaft_hz),
        "fault": case.fault or "-",
        "n_targets": n_targets,
        "fault_recall": harmonic_recall(peaks, fault_hz, n_harmonics=n_targets),
        "scipy_n_peaks": int(scipy_peaks.size),
        "scipy_fault_recall": harmonic_recall(scipy_peaks, fault_hz, n_harmonics=n_targets),
        "scipy_shaft_recall": harmonic_recall(scipy_peaks, shaft_hz),
    }
    if not case.fault:
        for label, selected in (("false_alarm", peaks), ("scipy_false_alarm", scipy_peaks)):
            row[label] = max(
                harmonic_recall(selected, mult * shaft_hz, n_harmonics=5)
                for mult in SKF_6205_DE.values()
            )
    return row


def main(argv: Sequence[str] | None = None) -> int:
    """Print the recall table for every case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-info",
        default=None,
        help='JSON detector overrides, e.g. \'{"DH": 1, "MP": 500}\'',
    )
    args = parser.parse_args(argv)

    case_info = None
    if args.case_info:
        import json

        case_info = json.loads(args.case_info)

    print(f"{'case':>5}  {'description':<28} {'peaks':>6} {'fault':>5} {'recall':>7} {'shaft':>7}")
    print("-" * 74)
    for case in CASES:
        row = evaluate(case, case_info=case_info)
        for prefix, label in (("", case.description), ("scipy_", "ranked find_peaks")):
            score = (
                f"{row[prefix + 'fault_recall']}/{row['n_targets']}"
                if case.fault
                else f"FA {row[prefix + 'false_alarm']}/5"
            )
            print(
                f"{case.tag:>5}  {label:<28} {row[prefix + 'n_peaks']:>6} "
                f"{row['fault']:>5} {score:>7} {row[prefix + 'shaft_recall']}/8"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
