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
  recompute   The strategy, fold and signal tables re-derive from trial_returns.csv
  permutation Permutation p-values and percentiles re-derive from the stored null draws
  document    ARCHITECTURE.md re-renders from the current artifacts, and the README
              table is what they say
  rerun       The whole study, from prices to permutation draws, gives the same
              artifacts again (about half a minute)

The downloaded Yahoo prices are not committed, so `rerun` needs a machine that has
data/raw/adjusted_close.csv. Without it the check is reported as SKIP, never as PASS.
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
    "artifacts/cointegration_results.csv",
    "artifacts/fold_summary.csv",
    "artifacts/permutation_null.csv",
    "artifacts/permutation_summary.csv",
    "artifacts/run_metadata.json",
    "artifacts/signal_summary.csv",
    "artifacts/strategy_summary.csv",
    "artifacts/trial_returns.csv",
    "docs/ARCHITECTURE.template.md",
]

# Too large, or not ours to redistribute. Pinned, and checked where present.
LOCAL_ONLY = [
    "artifacts/all_trial_daily.csv",
    "artifacts/primary_daily.csv",
    "data/raw/adjusted_close.csv",
]
SKIPPED: list[str] = []

TOL = 1e-9


def _hdr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def sha256_file(path: Path) -> str:
    """Hash with line endings normalised: every pinned file is text, and Git may
    check it out with either kind."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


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
    for rel in HASHED + LOCAL_ONLY:
        path = ROOT / rel
        if rel in LOCAL_ONLY and not path.exists():
            print(f"  [SKIP] {rel} is not in the repository")
            continue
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
    from stat_arb_kalman.metrics import summarize_folds, summarize_signals, summarize_trials
    from stat_arb_kalman.robustness import add_deflated_sharpe

    metadata = json.loads((ARTIFACTS / "run_metadata.json").read_text(encoding="utf-8"))
    annualization = int(metadata["configuration"]["annualization"])

    all_daily = pd.read_csv(ARTIFACTS / "trial_returns.csv")
    primary = all_daily[all_daily["pair"].eq(metadata["primary_pair"])]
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

    ok &= _compare_frames(
        "signal_summary.csv", summarize_signals(all_daily),
        pd.read_csv(ARTIFACTS / "signal_summary.csv"),
        keys=["pair", "model"],
        columns=["trade_entries", "days_in_position", "z_score_std", "days_beyond_entry"],
    )

    # Net return and cost follow from the other columns of the same row.
    cost_rate = (metadata["configuration"]["commission_bps"] + metadata["configuration"]["slippage_bps"]) / 10_000
    worst = max(
        float((all_daily["turnover"] * cost_rate - all_daily["trading_cost"]).abs().max()),
        float((all_daily["gross_return"] - all_daily["trading_cost"] - all_daily["net_return"]).abs().max()),
    )
    if worst > TOL:
        print(f"  [FAIL] trial_returns.csv: net return is not gross return minus turnover cost ({worst:.1e})")
        ok = False
    else:
        print(f"  [ok] trial_returns.csv: net = gross - turnover x {cost_rate:.4f} on all {len(all_daily):,} rows")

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

    The shuffles themselves are repeated by the rerun check. What is
    recomputed here is every statistic summarising them, which is where an
    off-by-one or a one-sided/two-sided slip would hide."""
    _hdr("CHECK: recompute permutation statistics from the stored null draws")
    from stat_arb_kalman.metrics import annualized_sharpe

    metadata = json.loads((ARTIFACTS / "run_metadata.json").read_text(encoding="utf-8"))
    annualization = int(metadata["configuration"]["annualization"])
    declared = int(metadata["configuration"]["permutations"])

    null = pd.read_csv(ARTIFACTS / "permutation_null.csv")
    stored = pd.read_csv(ARTIFACTS / "permutation_summary.csv")
    primary = pd.read_csv(ARTIFACTS / "trial_returns.csv")
    primary = primary[primary["pair"].eq(metadata["primary_pair"])]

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


def _check_readme() -> bool:
    metadata = json.loads((ARTIFACTS / "run_metadata.json").read_text(encoding="utf-8"))
    pair = metadata["primary_pair"]
    summary = pd.read_csv(ARTIFACTS / "strategy_summary.csv")
    net = summary[summary["pair"].eq(pair) & summary["basis"].eq("net")].set_index("model")
    permutation = pd.read_csv(ARTIFACTS / "permutation_summary.csv").set_index("model")
    signals = pd.read_csv(ARTIFACTS / "signal_summary.csv")
    signals = signals[signals["pair"].eq(pair)].set_index("model")
    screen = pd.read_csv(ARTIFACTS / "cointegration_results.csv").set_index("pair")
    expected = [f"(p = {screen.loc[pair, 'coint_p_value']:.4f})"]
    for model, label in (("static", "Static OLS"), ("kalman", "Kalman filter"), ("nn", "Neural network")):
        row = net.loc[model]
        expected.append(
            f"| {label} | {row['total_return'] * 100:.2f}% | {row['sharpe']:.3f} "
            f"| {row['deflated_sharpe_probability'] * 100:.1f}% "
            f"| {permutation.loc[model, 'one_sided_p_value']:.4f} | {signals.loc[model, 'trade_entries']} |"
        )
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    missing = [row for row in expected if row not in text]
    for row in missing:
        print(f"  [FAIL] README.md does not contain: {row}")
    if not missing:
        print("  [ok] README.md results table matches the artifacts")
    return not missing


def check_document() -> bool:
    """ARCHITECTURE.md must re-render byte-for-byte from the current artifacts.

    This is the strongest claim the project makes about itself: the write-up is
    generated, not transcribed. If a table was hand-edited, or an artifact was
    regenerated without re-rendering the document, this diff catches it."""
    _hdr("CHECK: re-render ARCHITECTURE.md from artifacts and diff")
    import tempfile

    from stat_arb_kalman.config import ResearchConfig
    from stat_arb_kalman.report import render_architecture

    committed = (ROOT / "ARCHITECTURE.md").read_bytes().replace(b"\r\n", b"\n")
    with tempfile.TemporaryDirectory() as tmp:
        regenerated_path = Path(tmp) / "ARCHITECTURE.md"
        render_architecture(
            ResearchConfig(artifact_dir=ARTIFACTS),
            ROOT / "docs" / "ARCHITECTURE.template.md",
            regenerated_path,
        )
        regenerated = regenerated_path.read_bytes().replace(b"\r\n", b"\n")

    readme_ok = _check_readme()
    if committed == regenerated:
        print(f"  [ok] ARCHITECTURE.md is identical to a fresh render ({len(committed):,} bytes)")
        return readme_ok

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


def check_rerun() -> bool:
    """Run the study again from the cached prices and compare every artifact."""
    _hdr("CHECK: rerun the study from the cached prices")
    import tempfile

    from stat_arb_kalman.config import ResearchConfig
    from stat_arb_kalman.pipeline import run_full_analysis

    if not (ROOT / "data" / "raw" / "adjusted_close.csv").exists():
        print("  [SKIP] data/raw/adjusted_close.csv is not in the repository.")
        print("         Download it with: python -m stat_arb_kalman download")
        SKIPPED.append("rerun")
        return True

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        run_full_analysis(ResearchConfig(data_dir=ROOT / "data" / "raw", artifact_dir=Path(tmp)))
        for name in ("cointegration_results", "trial_returns", "strategy_summary", "fold_summary",
                     "signal_summary", "permutation_summary", "permutation_null"):
            fresh = pd.read_csv(Path(tmp) / f"{name}.csv")
            stored = pd.read_csv(ARTIFACTS / f"{name}.csv")
            try:
                pd.testing.assert_frame_equal(fresh, stored, check_exact=False, rtol=1e-7, atol=1e-9)
                print(f"  [ok] {name}.csv: {len(stored):,} rows come out the same")
            except AssertionError as error:
                print(f"  [FAIL] {name}.csv: {str(error).splitlines()[0]}")
                ok = False
    return ok


def update_manifest() -> int:
    payload = {
        "_comment": (
            "SHA-256 of every artifact whose bytes back a reported number. "
            "Regenerate with: .venv\\Scripts\\python.exe scripts\\verify.py --update-manifest"
        ),
        "sha256": {},
    }
    for rel in HASHED + LOCAL_ONLY:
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
    "rerun": check_rerun,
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
        print(f"  {name:<12} {'SKIP' if name in SKIPPED else 'PASS' if passed else 'FAIL'}")
    failed = [name for name, passed in results.items() if not passed]
    print()
    if failed:
        print(f"FAILURES PRESENT: {', '.join(failed)}")
        return 1
    print(f"ALL CHECKS PASS EXCEPT SKIPPED: {', '.join(SKIPPED)}" if SKIPPED else "ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
