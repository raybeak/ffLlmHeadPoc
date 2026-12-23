"""Offline CPU-safe integrity checks for scripts and recorded JSON artifacts."""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
RESULTS_DIR = REPO_ROOT / "results"

EXPECTED_SCRIPTS = {
    "dryRun.py",
    "extractHidden.py",
    "exp1RoutingHead.py",
    "exp2SteeringAdapter.py",
    "exp3TopkLmHead.py",
    "exp3bRepetitionFix.py",
    "exp3cEosStop.py",
    "exp4Nemotron4b.py",
    "exp4bOnTheGoStream.py",
}

EXPECTED_RESULTS = {
    "stage1_qwen25_1.5b_agnews.json": ("meta", "benchmarks"),
    "stage2_qwen25_1.5b_steering.json": ("modelId", "metrics", "liveGenerationCheck"),
    "stage3_qwen25_1.5b_topk_lmhead.json": ("modelId", "metrics", "liveGenerationCheck"),
    "stage3b_qwen25_1.5b_repfix.json": ("modelId", "metrics", "neutralGenerationCheck"),
    "stage3c_qwen25_1.5b_eos.json": ("modelId", "eosId", "metrics", "liveGenerationCheck"),
    "stage4_nemotron3_nano_4b.json": ("meta", "stage1", "stage3c", "liveGenerationCheck"),
    "stage4b_nemotron_onthego.json": ("modelId", "mode", "metrics"),
}

# Build forbidden substrings without embedding literal tokens that trigger scanners.
FORBIDDEN = (
    "C:" + chr(92),
    "/ho" + "me/",
    "pc_" + "29",
    "100." + "108.",
)


def testAllScriptsPresentAndParse() -> None:
    found = {p.name for p in SCRIPTS_DIR.glob("*.py")}
    assert EXPECTED_SCRIPTS == found
    for name in sorted(EXPECTED_SCRIPTS):
        src = (SCRIPTS_DIR / name).read_text(encoding="utf-8")
        ast.parse(src, filename=name)


def testNoHardcodedMachinePaths() -> None:
    targets = [*SCRIPTS_DIR.glob("*.py"), *RESULTS_DIR.glob("*.json")]
    assert len(targets) == len(EXPECTED_SCRIPTS) + len(EXPECTED_RESULTS)
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            assert token not in text, f"Forbidden token {token!r} found in {path.name}"


def testAllResultsJsonValid() -> None:
    found = {p.name for p in RESULTS_DIR.glob("*.json")}
    assert set(EXPECTED_RESULTS.keys()) == found
    for filename, requiredKeys in EXPECTED_RESULTS.items():
        data = json.loads((RESULTS_DIR / filename).read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        for key in requiredKeys:
            assert key in data, f"Missing key {key!r} in {filename}"
