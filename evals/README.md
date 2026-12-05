# Wispy Evaluation Suite

Test suite for verifying that wispy's transcription and cleanup passes generalize correctly, not just copy examples from the prompt.

## Running the evals

```bash
uv run python -m evals.run_evals
```

## Test categories

- **normal**: Basic transcription cleanup (punctuation, fillers, stutters, technical terms, numbers)
- **self_correction**: Novel self-correction patterns not in the prompt examples
- **edge_case**: Cases where corrections should NOT be applied (quoted speech, meta-discussion)

## Adding new tests

Add new `TestCase` entries to the appropriate list in `run_evals.py`. Each test should be a *novel* pattern that tests generalization, not a copy of the examples in the cleanup prompt.

## Why this matters

Testing with the exact examples from the prompt is meaningless — it only verifies the model can copy what it was shown. These tests verify the model actually understands the correction patterns and can apply them to new situations.