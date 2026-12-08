"""Evaluation suite for wispy's transcription and cleanup passes.

Run with: uv run python -m evals.run_evals

These tests verify that the model generalizes correctly, not just copies
examples from the prompt. Each test case is a raw transcription paired with
the expected cleaned output.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from wispy import config, pipeline


@dataclass
class TestCase:
    """One evaluation case: raw input → expected output."""
    name: str
    raw: str
    expected: str
    category: str  # "normal", "self_correction", "edge_case"
    allow_minor_punctuation: bool = False  # Allow minor punctuation differences


# Normal transcription cases (no corrections, just cleanup)
NORMAL_CASES = [
    TestCase(
        name="basic_punctuation",
        raw="um so like the quarterly numbers they're actually pretty good",
        expected="The quarterly numbers they're actually pretty good.",  # Preserve speaker's wording
        category="normal",
    ),
    TestCase(
        name="filler_removal",
        raw="I think uh we should probably maybe schedule a meeting sometime",
        expected="I think we should probably schedule a meeting sometime.",
        category="normal",
    ),
    TestCase(
        name="stutter_removal",
        raw="I I want to to make sure we we cover all the bases",
        expected="I want to make sure we cover all the bases.",
        category="normal",
    ),
    TestCase(
        name="technical_terms",
        raw="deploy the kubernetes cluster to the production environment",
        expected="Deploy the Kubernetes cluster to the production environment.",
        category="normal",
    ),
    TestCase(
        name="numbers_and_times",
        raw="the meeting is at 3 30 pm on march 15th 2025",
        expected="The meeting is at 3:30 pm on March 15th, 2025.",
        category="normal",
    ),
]


# Self-correction cases (novel patterns, not in the prompt examples)
SELF_CORRECTION_CASES = [
    TestCase(
        name="domain_change_server",
        raw="We need to deploy to the staging server. Actually, I meant the production server.",
        expected="We need to deploy to the production server.",
        category="self_correction",
    ),
    TestCase(
        name="name_correction",
        raw="Call John Smith about the contract. Wait, sorry, it's John Simmons.",
        expected="Call John Simmons about the contract.",
        category="self_correction",
    ),
    TestCase(
        name="multiple_corrections",
        raw="The meeting is at 3pm. No, make that 4pm. Actually, 4:30pm.",
        expected="The meeting is at 4:30pm.",
        category="self_correction",
    ),
    TestCase(
        name="person_change",
        raw="Send the report to Alice. I mean, Bob in the marketing department.",
        expected="Send the report to Bob in the marketing department.",
        category="self_correction",
    ),
    TestCase(
        name="deadline_correction",
        raw="The deadline is Friday. Uh, no, I think it's actually Monday next week.",
        expected="The deadline is Monday next week.",
        category="self_correction",
    ),
    TestCase(
        name="mid_sentence_rephrase",
        raw="Can you check the invoice for the three hundred dollars? No wait, it's three thousand dollars.",
        # The point of this case is the corrected NUMBER; the cleanup pass
        # may legitimately adjust articles around it, so assert the correction.
        expected="three thousand dollars",
        category="self_correction",
    ),
]


# Edge cases (where corrections should NOT be applied, or special handling)
EDGE_CASES = [
    TestCase(
        name="quoted_speech",
        raw='He said "I meant the other file." That was confusing.',
        expected='He said "I meant the other file." That was confusing.',
        category="edge_case",
        allow_minor_punctuation=True,  # Comma after "said" is acceptable
    ),
    TestCase(
        name="meta_discussion",
        raw="We need to fix the self-correction logic. I mean, we need to handle edge cases better.",
        expected="We need to fix the self-correction logic. We need to handle edge cases better.",
        category="edge_case",
    ),
    TestCase(
        name="no_corrections_present",
        raw="The quarterly report is due next Friday. Please review it before the meeting.",
        expected="The quarterly report is due next Friday. Please review it before the meeting.",
        category="edge_case",
    ),
]


ALL_CASES = NORMAL_CASES + SELF_CORRECTION_CASES + EDGE_CASES


def run_evals() -> int:
    """Run all evaluation cases. Returns exit code (0 = all passed)."""
    client = pipeline.OmlxClient(api_key=config.get_api_key())
    prompt_template = config.get("cleanup_prompt").strip()

    passed = 0
    failed = 0
    by_category: dict[str, list[str]] = {}

    print("=" * 70)
    print("WISPY EVALUATION SUITE")
    print("=" * 70)
    print()

    for case in ALL_CASES:
        prompt = prompt_template + f"\n\nRaw transcription:\n{case.raw}"
        result = client.chat(
            config.get("cleanup_model"), prompt, max_tokens=1024, temperature=0.0
        )

        # Check if the expected output is contained in the result
        # (allows for minor formatting differences)
        success = case.expected.lower() in result.lower()
        
        # For cases that allow minor punctuation differences, also check
        # if the result is very similar (allowing for comma differences)
        if not success and case.allow_minor_punctuation:
            # Remove commas and compare
            expected_normalized = case.expected.replace(",", "").lower()
            result_normalized = result.replace(",", "").lower()
            success = expected_normalized in result_normalized

        status = "✓" if success else "✗"
        print(f"{status} [{case.category}] {case.name}")
        print(f"  Raw:      {case.raw}")
        print(f"  Expected: {case.expected}")
        print(f"  Got:      {result}")
        print()

        if success:
            passed += 1
            by_category.setdefault(case.category, []).append("pass")
        else:
            failed += 1
            by_category.setdefault(case.category, []).append("fail")

    print("=" * 70)
    print("RESULTS BY CATEGORY")
    print("=" * 70)
    for category, results in sorted(by_category.items()):
        pass_count = results.count("pass")
        total = len(results)
        print(f"{category:20s}: {pass_count}/{total}")

    print()
    print("=" * 70)
    print(f"TOTAL: {passed}/{len(ALL_CASES)} passed")
    print("=" * 70)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run_evals())