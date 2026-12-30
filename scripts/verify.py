"""Recompute every reported metric from saved artifacts and check it against hashes.

    .venv\\Scripts\\python.exe scripts\\verify.py              # run everything
    .venv\\Scripts\\python.exe scripts\\verify.py recompute    # one check by name
    .venv\\Scripts\\python.exe scripts\\verify.py --update-manifest

A backtest is the easiest kind of research to fool yourself with, so this
project's defence is that no reported number is typed by hand: ARCHITECTURE.md
is rendered from the persisted artifacts. This script closes the loop by
re-deriving those artifacts from the rawest thing on disk — the per-day return
streams — and then re-rendering the document and diffing it.

Checks:
  integrity   Artifacts still hash to the values recorded in the manifest
  recompute   strategy_summary.csv and fold_summary.csv re-derive from the daily returns
  permutation Permutation p-values and percentiles re-derive from the stored null draws
  document    ARCHITECTURE.md re-renders byte-for-byte from the current artifacts

Not verifiable without rerunning the study (integrity-hashed only):
  permutation_null.csv — 2000 shuffled label draws per model. The *summary*
  statistics computed from those draws are recomputed below; regenerating the
  draws themselves means rerunning the robustness stage.
  data/raw/adjusted_close.csv — the downloaded price history. Everything
  downstream is pinned to its hash, so a silent data revision fails this script.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MANIFEST = ROOT / "scripts" / "metrics_manifest.json"
ARTIFACTS = ROOT / "artifacts"

HASHED = [
    "artifacts/all_trial_daily.csv",
    "artifacts/cointegration_results.csv",
    "artifacts/fold_summary.csv",
    "artifacts/permutation_null.csv",
    "artifacts/permutation_summary.csv",
    "artifacts/primary_daily.csv",
    "artifacts/run_metadata.json",
    "artifacts/strategy_summary.csv",
    "data/raw/adjusted_close.csv",
    "docs/ARCHITECTURE.template.md",
]

TOL = 1e-9


def _hdr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_manifest() -> dict:
    if not MANIFEST.exists():
        raise SystemExit(
            f"{MANIFEST} is missing. Create it with:\n"
            "    .venv\\Scripts\\python.exe scripts\\verify.py --update-manifest"
        )
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def check_integrity() -> bool:
    """Every pinned artifact still hashes to its recorded SHA-256."""
    _hdr("CHECK: artifact integrity (SHA-256)")
    recorded = _load_manifest()["sha256"]
    ok = True
    for rel in HASHED:
        path = ROOT / rel
        if not path.exists():
            print(f"  [MISSING] {rel}")
            ok = False
            continue
        actual = sha256_file(path)
        expected = recorded.get(rel)
        if expected is None:
            print(f"  [UNPINNED] {rel} - not in manifest")
            ok = False
        elif actual != expected:
            print(f"  [CHANGED] {rel}")
            print(f"      recorded {expected}")
            print(f"      actual   {actual}")
            ok = False
        else:
            print(f"  [ok] {rel}  {actual[:16]}...")
    return ok


def _compare_frames(label: str, recomputed: pd.DataFrame, stored: pd.DataFrame,
                    keys: list[str], columns: list[str]) -> bool:
    left = recomputed.set_index(keys).sort_index()
    right = stored.set_index(keys).sort_index()
    if list(left.index) != list(right.index):
        print(f"  [FAIL] {label}: row keys differ")
        return False
    ok = True
    worst = 0.0
    compared = 0
    for column in columns:
        if column not in left.columns or column not in right.columns:
            continue
        a = pd.to_numeric(left[column], errors="coerce")
        b = pd.to_numeric(right[column], errors="coerce")
        both_nan = a.isna() & b.isna()
        difference = (a - b).abs().fillna(0.0).where(~both_nan, 0.0)
        compared += int((~both_nan).sum())
        if (a.isna() != b.isna()).any():
            print(f"  [FAIL] {label}.{column}: NaN pattern differs")
            ok = False
        if float(difference.max()) > TOL:
            print(f"  [FAIL] {label}.{column}: max abs diff {float(difference.max()):.3e}")
            ok = False
        worst = max(worst, float(difference.max()))
    if ok:
        print(f"  [ok] {label}: {len(left)} rows x {len(columns)} columns "
              f"({compared} values) reproduce; worst abs diff {worst:.3e}")
    return ok


def check_recompute() -> bool:
    """Rebuild the performance tables from the per-day return streams.

    Every Sharpe, drawdown and cost figure the study reports is a pure function
    of the daily gross/net return columns. Recomputing them with the project's
    own metric code, from the persisted daily file, is the check that catches a
    summary table edited after the fact."""
    _hdr("CHECK: recompute summary tables from the daily return streams")
    from stat_arb_kalman.metrics import summarize_folds, summarize_trials
    from stat_arb_kalman.robustness import add_deflated_sharpe

    metadata = json.loads((ARTIFACTS / "run_metadata.json").read_text(encoding="utf-8"))
    annualization = int(metadata["configuration"]["annualization"])

    all_daily = pd.read_csv(ARTIFACTS / "all_trial_daily.csv")
    primary = pd.read_csv(ARTIFACTS / "primary_daily.csv")
    stored_summary = pd.read_csv(ARTIFACTS / "strategy_summary.csv")
    stored_folds = pd.read_csv(ARTIFACTS / "fold_summary.csv")

    ok = True

    recomputed_summary = add_deflated_sharpe(
        summarize_trials(all_daily, annualization), all_daily, annualization
    )
    ok &= _compare_frames(
        "strategy_summary.csv", recomputed_summary, stored_summary,
        keys=["pair", "model", "basis"],
        columns=["observations", "total_return", "annualized_return",
                 "annualized_volatility", "sharpe", "max_drawdown",
                 "max_drawdown_duration_days", "hit_rate", "worst_day", "best_day",
                 "total_turnover", "total_cost", "deflated_sharpe_probability",
                 "dsr_benchmark_sharpe"],
    )

    # fold_summary.csv covers the primary pair only, matching the pipeline.
    ok &= _compare_frames(
        "fold_summary.csv", summarize_folds(primary, annualization), stored_folds,
        keys=["pair", "model", "fold", "basis"],
        columns=["observations", "total_return", "annualized_return",
                 "annualized_volatility", "sharpe", "max_drawdown",
                 "max_drawdown_duration_days", "hit_rate", "worst_day", "best_day",
                 "trading_days", "trade_entries"],
    )

    # The primary pair's daily file must be the same stream as its slice of the
    # all-trial file; the document reads the former and the tables the latter.
    primary_pair = str(metadata["primary_pair"])
    slice_of_all = all_daily[all_daily["pair"].eq(primary_pair)]
    for column in ("gross_return", "net_return", "turnover", "trading_cost"):
        a = primary.sort_values(["model", "date"])[column].to_numpy(dtype=float)
        b = slice_of_all.sort_values(["model", "date"])[column].to_numpy(dtype=float)
        if a.shape != b.shape or float(np.abs(a - b).max()) > TOL:
            print(f"  [FAIL] primary_daily.csv {column} differs from its slice of all_trial_daily.csv")
            ok = False
    print(f"  [ok] primary_daily.csv ({primary_pair}) agrees with all_trial_daily.csv on all return columns")

    # A trial that never traded must still be counted in the multiple-testing
    # penalty; silently dropping it would inflate every other DSR.
    trials = int(metadata["number_of_trials"])
    net = stored_summary[stored_summary["basis"].eq("net")]
    if len(net) != trials:
        print(f"  [FAIL] run_metadata says {trials} trials, strategy_summary has {len(net)} net rows")
        ok = False
    else:
        zero_trade = net[net["annualized_volatility"].eq(0.0)]
        print(f"  [ok] all {trials} declared trials present in the DSR penalty "
              f"({len(zero_trade)} of them zero-trade, counted but with undefined Sharpe)")
    return bool(ok)


def check_permutation() -> bool:
    """Re-derive each permutation p-value from the stored null draws.

    The 2000 shuffles are not repeated - they are the experiment. What is
    recomputed is every statistic summarising them, which is where an
    off-by-one or a one-sided/two-sided slip would hide."""
    _hdr("CHECK: recompute permutation statistics from the stored null draws")
    from stat_arb_kalman.metrics import annualized_sharpe

    metadata = json.loads((ARTIFACTS / "run_metadata.json").read_text(encoding="utf-8"))
    annualization = int(metadata["configuration"]["annualization"])
    declared = int(metadata["configuration"]["permutations"])

    null = pd.read_csv(ARTIFACTS / "permutation_null.csv")
    stored = pd.read_csv(ARTIFACTS / "permutation_summary.csv")
    primary = pd.read_csv(ARTIFACTS / "primary_daily.csv")

    ok = True
    for _, row in stored.iterrows():
        model = row["model"]
        draws = null[null["model"].eq(model)]["sharpe"].to_numpy(dtype=float)
        finite = draws[np.isfinite(draws)]

        if len(draws) != declared:
            print(f"  [FAIL] {model}: {len(draws)} null draws stored, config declares {declared}")
            ok = False

        actual = annualized_sharpe(primary[primary["model"].eq(model)]["net_return"], annualization)
        recomputed = {
            "actual_sharpe": float(actual),
            "null_mean_sharpe": float(np.mean(finite)),
            "null_std_sharpe": float(np.std(finite, ddof=1)),
            "null_5pct_sharpe": float(np.quantile(finite, 0.05)),
            "null_50pct_sharpe": float(np.quantile(finite, 0.50)),
            "null_95pct_sharpe": float(np.quantile(finite, 0.95)),
            "percentile": float(100.0 * np.mean(finite < actual)),
            "one_sided_p_value": float((int(np.sum(finite >= actual)) + 1) / (len(finite) + 1)),
            "permutations": float(len(finite)),
        }
        bad = [k for k, v in recomputed.items() if abs(v - float(row[k])) > TOL]
        if bad:
            for key in bad:
                print(f"  [FAIL] {model}.{key}: recomputed {recomputed[key]!r} stored {row[key]!r}")
            ok = False
        else:
            print(f"  [ok] {model}: all 9 statistics reproduce from {len(finite)} null draws "
                  f"(p={recomputed['one_sided_p_value']:.4f}, pct={recomputed['percentile']:.1f})")
    return ok


def check_document() -> bool:
    """ARCHITECTURE.md must re-render byte-for-byte from the current artifacts.

    This is the strongest claim the project makes about itself: the write-up is
    generated, not transcribed. If a table was hand-edited, or an artifact was
    regenerated without re-rendering the document, this diff catches it."""
    _hdr("CHECK: re-render ARCHITECTURE.md from artifacts and diff")
    import tempfile

    from stat_arb_kalman.config import ResearchConfig
    from stat_arb_kalman.report import render_architecture

    committed = (ROOT / "ARCHITECTURE.md").read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        regenerated_path = Path(tmp) / "ARCHITECTURE.md"
        render_architecture(
            ResearchConfig(),
            ROOT / "docs" / "ARCHITECTURE.template.md",
            regenerated_path,
        )
        regenerated = regenerated_path.read_bytes()

    if committed == regenerated:
        print(f"  [ok] ARCHITECTURE.md is byte-identical to a fresh render ({len(committed):,} bytes)")
        return True

    print(f"  [FAIL] ARCHITECTURE.md differs from a fresh render "
          f"(committed {len(committed):,} bytes, rendered {len(regenerated):,} bytes)")
    import difflib
    diff = difflib.unified_diff(
        committed.decode("utf-8").splitlines(),
        regenerated.decode("utf-8").splitlines(),
        "ARCHITECTURE.md (committed)", "ARCHITECTURE.md (rendered)", lineterm="", n=1,
    )
    for line in list(diff)[:40]:
        print(f"      {line}")
    return False


def update_manifest() -> int:
    payload = {
        "_comment": (
            "SHA-256 of every artifact whose bytes back a reported number. "
            "Regenerate with: .venv\\Scripts\\python.exe scripts\\verify.py --update-manifest"
        ),
        "sha256": {},
    }
    for rel in HASHED:
        path = ROOT / rel
        if not path.exists():
            print(f"  [MISSING] {rel} - skipped")
            continue
        payload["sha256"][rel] = sha256_file(path)
        print(f"  pinned {rel}")
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {MANIFEST}")
    return 0


CHECKS = {
    "integrity": check_integrity,
    "recompute": check_recompute,
    "permutation": check_permutation,
    "document": check_document,
}


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--update-manifest":
        return update_manifest()

    selected = argv or list(CHECKS)
    unknown = [name for name in selected if name not in CHECKS]
    if unknown:
        print(f"unknown check(s): {', '.join(unknown)}")
        print(f"available: {', '.join(CHECKS)}")
        return 2

    results = {name: CHECKS[name]() for name in selected}

    _hdr("SUMMARY")
    for name, passed in results.items():
        print(f"  {name:<12} {'PASS' if passed else 'FAIL'}")
    failed = [name for name, passed in results.items() if not passed]
    print()
    if failed:
        print(f"FAILURES PRESENT: {', '.join(failed)}")
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
