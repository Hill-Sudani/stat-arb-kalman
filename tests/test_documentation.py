import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_architecture_contains_required_learning_and_result_sections() -> None:
    architecture = (PROJECT_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    required_phrases = [
        "## 1. Foundations: stationarity and cointegration",
        "## 3. Walk-forward validation",
        "## 4. Adaptive hedge ratio: Kalman filter",
        "### 6.2 Deflated Sharpe Ratio",
        "### 6.3 Monte Carlo permutation test",
        "## 7. Results and honest conclusion",
        "## 9. What to verify manually",
        "## 11. Likely interview questions",
        "python -m stat_arb_kalman run-all --permutations 2000",
    ]
    assert all(phrase in architecture for phrase in required_phrases)
    assert "{{" not in architecture


def test_architecture_has_at_least_twenty_numbered_interview_questions() -> None:
    architecture = (PROJECT_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    interview_section = architecture.split("## 11. Likely interview questions", maxsplit=1)[1]
    questions = re.findall(r"^### \d+\.", interview_section, flags=re.MULTILINE)
    assert len(questions) >= 20
