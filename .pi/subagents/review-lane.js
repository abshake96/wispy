const [correctness, regressions] = await runs.all([
  {
    key: "review-correctness",
    label: "Review audit-fix correctness",
    agent: "worker",
    model: "splash-8002/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
    cwd: "/Users/abhisheksatish/Documents/Work/vaice-small-test",
    task: `READ-ONLY REVIEW — do not edit, create, or delete any files, and do not commit.

Repo: /Users/abhisheksatish/Documents/Work/vaice-small-test (branch main). Read AGENTS.md first for architecture and hard-won constraints.

Scope: review the last 4 commits for CORRECTNESS of the fixes themselves:
  git log --oneline -5   (top: 62acd9d Phase 4, 18f4c39 Phase 3, 98b1f5e Phase 2, f8a04fb P1/P2)
  git diff b9a7385..HEAD

The commits implement audit findings:
1. f8a04fb: _finish_recording() shared by key-release and 30s-cap paths (was: cap discarded audio and wedged the icon); mic now opens BEFORE AX context capture in _start_recording (was: capture first, clipping speech on complex AX trees). New tests/test_main_flow.py.
2. 98b1f5e: config._CONTEXT_OFF_FILE now computed per call (was import-time, defeating test isolation and clobbering real user config); menubar edit-callback test no longer opens TextEdit; eval case user_verbatim (verbatim copy of a prompt few-shot) replaced with a numeric self-correction case.
3. 18f4c39: DEFAULT_MODEL_REPO derived from DEFAULT_MODEL_ID (was hardcoded, divergence risk); clipboard restore skipped when pyperclip.paste() fails (was: clobbered clipboard with ""); menu-path model fetch uses 3s timeout threaded through admin_models/get_model_lists (was 30s on the rumps main thread).
4. 62acd9d: menubar setup-flow dedup (_on_setup_action, _setup_status, _setup_failed); test helpers moved to conftest.py; test_find_cli rewritten to exercise real logic; install_via_pip parses port from OMLX_BASE_URL; StatusCallback type hints; dead include_field_text param removed from capture_context; stale docstrings fixed.

For each commit check with fresh eyes:
- Does the fix actually fix the stated problem, or does it introduce a new one?
- Race conditions and thread-safety (especially the _finish_recording refactor: _cap_timer firing concurrently with key release; the lock discipline in _start_recording after the reorder — capture now happens INSIDE _rec_lock after _recording=True; is that safe given _stop_recording takes the same lock? Could the cap timer fire while capture is still running?)
- Behavior preservation: does anything change observable behavior beyond the stated fix?
- Test quality: do the new tests actually fail against the OLD code (i.e., are they real regression tests)? Spot-check by reading, not by reverting.
- The conftest.py FakeHTTPError now takes a body param — check all call sites still work.
- install_via_pip port parsing: urlparse(...).port on "http://localhost:8000" → 8000, on a URL without explicit port → None → fallback 8000. Any edge case (e.g. OMLX_BASE_URL with path, trailing slash)?

You may run: uv run pytest -q, git diff/show/log, read files. Do NOT modify anything, do NOT call the oMLX server.

Output: per-commit verdict (sound / issue found), any NEW bugs introduced with file:line and a suggested fix, and an overall accept/revise recommendation.`,
  },
  {
    key: "review-regressions",
    label: "Hunt for regressions & constraint violations",
    agent: "worker",
    model: "splash-8002/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
    cwd: "/Users/abhisheksatish/Documents/Work/vaice-small-test",
    task: `READ-ONLY REVIEW — do not edit, create, or delete any files, and do not commit.

Repo: /Users/abhisheksatish/Documents/Work/vaice-small-test (branch main). Read AGENTS.md fully — especially 'Hard-Won Constraints (do not regress)' and 'oMLX Integration'.

Scope: hunt for REGRESSIONS and CONSTRAINT VIOLATIONS introduced by the last 4 commits:
  git diff b9a7385..HEAD
(Commits: f8a04fb record-flow fixes, 98b1f5e test hygiene + eval swap, 18f4c39 robustness, 62acd9d simplification.)

Check specifically:
1. AGENTS.md constraints 1-11: does any change violate one? (e.g. menu rebuild from a callback = constraint 3; status-after-rebuild fighting = constraint 5; hardcoded localhost:8000 = constraint 7; unified context injection = constraint 9)
2. The menubar setup-flow refactor (Phase 4): _on_setup_action now backs BOTH 'Start oMLX Server' and 'Download Default Model'. Before, download-model also went through _run_setup_flow — verify the merged callback preserves both behaviors, including the rebuild=False handshake with _initial_setup_check and the ERROR-path rebuild in _setup_failed.
3. _build_menu now creates rumps.MenuItem("") instead of MenuItem("Initializing…") — any rumps behavior that depends on non-empty title for the status item?
4. capture_context() lost its include_field_text param — verify no caller (src/, tools/, tests/, evals/) passed it, and the un-indented block behaves identically to the old guarded one.
5. config.get_model_lists(timeout=...) signature change — verify all call sites and monkeypatches in tests still line up; check menubar passes timeout=3 and nothing else calls these with the old signature.
6. The eval swap: the new case asserts only "three thousand dollars" (the correction) — is that still a meaningful eval per the AGENTS eval rules (novel pattern, not a prompt example)? Does the prompt's few-shot list contain anything similar?
7. omlx_manager DEFAULT_MODEL_REPO = f"mlx-community/{DEFAULT_MODEL_ID}" — the old hardcoded value was "mlx-community/gemma-4-E2B-it-qat-4bit" and DEFAULT_TRANSCRIBE_MODEL is "gemma-4-E2B-it-qat-4bit": verify they produce the identical string today.
8. Tests: run uv run pytest -q twice in a row (isolation: does any test leak state into the next run?) and confirm no test touches the real ~/Library/Application Support/Wispy config (grep for CONFIG_DIR usage in tests).
9. README/AGENTS claims vs code for anything these commits touched.

You may run: uv run pytest, git commands, read files, grep. Do NOT modify anything; do NOT call the oMLX server; do NOT launch the menubar app.

Output: a checklist verdict per item above (pass/fail + evidence), any regression found with file:line and severity, and an overall accept/revise recommendation.`,
  },
]);
return [correctness.output, regressions.output];