# coding-agent

An autonomous agent that takes a task (eventually a GitHub issue), works in a sandboxed
copy of the repo, and produces a verified patch (eventually a PR).

Status: **M3**: GitHub issue in, verified and reviewed draft PR out. See the roadmap below.

## Quick start

```bash
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...          # Claude (default), or:
export OPENAI_API_KEY=...             # OpenAI: used automatically when it's the only key set

# Docker sandbox (Docker Desktop must be running)
agent solve --local examples/toy-calc @examples/toy-calc/ISSUE.md --image python:3.12

# Without Docker (runs commands on your machine: development only)
agent solve --local examples/toy-calc @examples/toy-calc/ISSUE.md --no-docker
```

### Model providers

| Provider | Key | Default model | Override |
|---|---|---|---|
| Anthropic | `ANTHROPIC_API_KEY` | `claude-opus-5-5` | `--model` |
| OpenAI | `OPENAI_API_KEY` | `gpt-5` | `--model` or `OPENAI_MODEL` |

If both keys are set, Claude is used; pass `--provider openai` to switch. `--effort` maps to
OpenAI's `reasoning_effort` (`xhigh`/`max` become `high`). The loop, tools, verification and
review work the same with either provider.

### From a GitHub issue

```bash
export GITHUB_TOKEN=...   # classic token with the public_repo scope (repo for private repos)

agent issue https://github.com/owner/repo/issues/123        # dry run: solve, then stop
# review runs/<id>/patch.diff and runs/<id>/pr_body.md
agent publish runs/<id>                                       # push branch, open a draft PR

agent issue <url> --pr            # skip the review stop (still a draft PR)
```

Nothing touches GitHub without `--pr` or `agent publish`, and publishing requires the checks to
have passed on the exact files being pushed. If you edit `runs/<id>/repo/` after the run, that
change is unverified: `agent publish --force` then opens it only as a draft labeled unverified.
`--force` never allows `--ready`, and interrupted runs can't be published at all.

`agent issue` first triages the issue. It skips issues that are closed, are pull requests,
are labeled wontfix/invalid/duplicate/question, already have an open linked PR, or are too
short to act on (`--force` overrides). The branch `agent/issue-<n>` goes to the upstream repo
if you have push access, otherwise to your fork (created if needed). The token is used only by
the host process: it is never written into the repo, so the sandbox cannot read it.

### How a fix gets checked

1. **Setup:** detects the project (Python, Node, Go, Rust), installs dependencies, runs the
   test suite once as a baseline, and then cuts the sandbox off the network. The agent is
   told the test command to use and which tests were already failing.
2. **Success criteria first:** the agent must record acceptance criteria, assumptions and open
   questions (`define_success`) before it can edit files. If the issue can't be resolved without
   a maintainer's decision, it stops and asks (`ask_for_clarification`) instead of guessing.
3. **Submit:** the agent names its regression tests as selectors (`tests/test_calc.py::test_pair`),
   never as commands. The test command comes from detection or `--test-cmd`.
4. **Verify:** independent of the agent, in a clean checkout of the exact files that would be
   published, in a fresh sandbox with no network:
   - the selected tests run and pass with the fix (skipped or deselected tests don't count);
   - they **fail** with the agent's source changes reverted (proof that they reproduce the bug);
   - the full suite has no new failures, and no test that passed at baseline stopped running;
   - changes to test configuration (`conftest.py`, `pytest.ini`, `package.json`, ...) are allowed
     but flagged, and need the review to pass.
5. **Review:** a separate model call (`--review-model` to use a different model) reviews the
   diff against the issue and the agent's acceptance criteria, like a strict maintainer would.
6. If verification or review fails, the problems are sent back to the agent, which keeps
   working (up to 2 rounds).

Every check ends as PASS, FAIL or ERROR (couldn't decide: crash, timeout, unreadable results).
Only PASS counts; a run that isn't PASS isn't published unless you pass `--force`, and then
only as a draft labeled unverified.

The verification results go into the PR body. Useful flags: `--test-cmd "..."`,
`--no-install`, `--no-verify`, `--no-review`, `--review-when-needed` (skip the review call for
small, verified changes with nothing flagged), `--allow-network`. Dependencies are installed
only in Docker, unless you pass `--install`.

#### Test runners

| Runner | Detected from | Per-test results from |
|---|---|---|
| pytest | `pyproject.toml`, `setup.py`, `requirements.txt`, ... | JUnit XML (`--junitxml`) |
| Go | `go.mod` | `go test -json` |
| Rust | `Cargo.toml` | `cargo test` output (libtest) |
| Jest, Vitest | `package.json` test script | JSON reporter (`--json` / `--reporter=json`) |

Other runners (mocha, `node --test`, ava, Maven, Gradle, `make test`, ...) still run, but their
results can't be read per test, so verification is ERROR (inconclusive) rather than PASS. Pass
`--test-cmd` with a supported runner where you can. When the baseline is already failing, the
PR says which tests were failing; the suite check covers only the others.

See [SECURITY.md](SECURITY.md) for the threat model.

Each run writes `runs/<timestamp>/` with `repo/` (the working copy), `git/` (the trusted
snapshot of its git history, outside the sandbox), `verify/` (test reports and logs of each
check), `trajectory.jsonl` (every model turn and tool call, in full), `patch.diff`,
`verification.json`, `review.json`, and for issues `run.json` and `pr_body.md`. Your original
repo is never modified.

Long runs stay within the model's context: when the prompt passes `compact_at_tokens`, old tool
outputs are replaced by short stubs (errors and the latest turns are kept) and a note restates
the acceptance criteria, changed files and last feedback. The trajectory keeps everything.

## Benchmarking on SWE-bench

`agent bench` runs the agent on real GitHub issues from
[SWE-bench](https://www.swebench.com) (Lite: 300 issues, Verified: 500), then grades the
results with the **official SWE-bench harness**. Resolution is decided only by the harness's
hidden tests, which the agent never sees.

```bash
# 1. Solve a random sample of 20 (requires Docker Desktop running)
agent bench run --dataset lite --limit 20 --seed 0 --workers 2

# 2. Grade with the official harness (pip install swebench; Linux, macOS or WSL)
agent bench grade bench/<name>

# 3. Report: resolve rate, cost per issue, time, and how often our checks agreed with the grader
agent bench report bench/<name>
```

How each instance runs:
- The environment is SWE-bench's prebuilt image for that instance (`swebench/sweb.eval.x86_64.*`),
  with the repo's exact dependencies. The repo is copied out of the image, and the agent works on
  that copy mounted back at `/testbed`. **The sandbox has no network**, so the fix can't be fetched from upstream.
- The agent sees only the issue text. The gold patch and the hidden tests stay on the host.
- In-loop verification checks the agent's own regression test: it must fail before the fix and pass after it.
  This works for pytest repos and Django. sympy relies on the review alone. Full suites aren't run, since they take hours on these repos.
- Whatever the agent leaves is its prediction, submitted or not. That's how SWE-bench scores agents.

Runs are resumable: re-running with the same `--name` skips finished instances.
`bench/<name>/` holds `predictions.jsonl` (the official format), `results.jsonl`,
`report.md`, and each instance's trajectory, patch, verification and review.

**Budget before a full run.** Each instance takes roughly 10–40 minutes and costs about
$0.50–$3, depending on model and effort; check with `--limit 10` first. Images take
several GB each: use `--remove-images` on long runs. On Windows, run the harness in WSL, or
grade in the cloud with [sb-cli](https://github.com/SWE-bench/sb-cli), then pass its report to
`agent bench report --grades`.

## Layout

| File | Role |
|---|---|
| `src/agent/loop.py` | Core loop: model → tool calls → results, until `submit` or a budget runs out |
| `src/agent/llm.py` | Claude API call (streaming, adaptive thinking, prompt caching, refusal fallback) |
| `src/agent/llm_openai.py` | OpenAI Chat Completions adapter (same interface as `llm.py`) |
| `src/agent/providers.py` | Picks the provider from `--provider` or whichever API key is set |
| `src/agent/tools/` | `bash`, `view_file`, `search`, `define_success`, `str_replace`, `create_file`, `ask_for_clarification`, `submit` |
| `src/agent/sandbox.py` | Docker container per run (only the repo is mounted, no network after setup); local fallback |
| `src/agent/workspace.py` | Copies or clones the repo; trusted git snapshot, candidate tree, diff, commit, push |
| `src/agent/runners.py` | Test-runner adapters: trusted commands, selector validation, per-test results |
| `src/agent/status.py` | PASS / FAIL / ERROR / SKIPPED, and how they combine |
| `src/agent/context.py` | Output truncation and context compaction |
| `src/agent/github.py` | GitHub API: issues, triage, forks, branches, pull requests |
| `src/agent/issue_flow.py` | Issue to task prompt, run record, PR body, publish |
| `src/agent/orchestrator.py` | Setup → agent loop → verify → review, with feedback retries |
| `src/agent/verify.py` | Project detection, baseline tests, clean-checkout fails-before/passes-after checks |
| `src/agent/review.py` | Independent diff review (structured JSON verdict) |
| `src/agent/prompts.py` | System prompt (static, so it stays cached) |
| `src/agent/bench/` | SWE-bench: dataset, per-instance images, runner, grading, report |
| `src/agent/config.py` | Model, effort, budgets |

## Roadmap

- [x] M1: loop on a local repo, sandbox, trajectory logs
- [x] M2: GitHub issue URL in → fork, branch, draft PR out (dry run by default)
- [x] M3: baseline tests, a reproduce-first phase, verify/retry, self-review of the diff
- [x] M4: SWE-bench runner (Lite/Verified), official grading, cost and verifier-agreement report
- [ ] M5: GitHub App trigger, job queue, parallel workers

```bash
pytest   # fake model and fake GitHub API; no keys or network needed
```
