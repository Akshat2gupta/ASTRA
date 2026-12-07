# Threat model

The agent reads untrusted text (issue bodies and comments, repository files,
command output), runs code it writes and code from the repository, and can open
pull requests with your GitHub token. This page lists what it defends against,
how, and what it does not.

## Assets

- **Credentials**: `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`, `GITHUB_TOKEN`, and anything in `.env`.
- **The host**: your files and processes outside the run directory.
- **Your GitHub identity**: pushes and PRs are made as you.
- **The verdict**: "checks passed" must mean the published change was independently verified.

## Attackers

1. **Prompt injection** through issue text, comments, repository files (READMEs, code
   comments, test fixtures) or tool output, steering the model.
2. **A misbehaving model** that games verification (fake test commands, skipped tests,
   edited test config) or tampers with its working copy.
3. **Malicious repository code** that runs during dependency installs and tests.

## Defenses

| Threat | Defense | Where |
|---|---|---|
| Model or repo code reads credentials | Keys and the GitHub token live only in the host process. Docker containers get no host environment and mount only the working copy. `LocalSandbox` commands get the environment with credential-like variables removed. | `sandbox.py` |
| Token visible to other processes | git authentication goes through `GIT_CONFIG_*` environment variables for that one command, not argv, and is never written to any `.git/config`. | `github.py`, `workspace.py` |
| Exfiltration over the network | The container is disconnected from the network after dependencies are installed and before the agent starts; if that can't be confirmed, the run stops. Verification containers start with `--network none`. Nothing in the container can reconnect (no Docker socket, no `NET_ADMIN`). `--allow-network` opts out. | `sandbox.py`, `orchestrator.py` |
| Container escape / privilege escalation | `--cap-drop ALL` plus a minimal set, `no-new-privileges`, memory and PID limits, no privileged mode. | `sandbox.py` |
| Code execution on the host through the agent's `.git` (hooks, `core.fsmonitor`, filter drivers) or push redirection (`url.*.insteadOf`) | The host never runs git with the agent's `.git`. Before the agent starts, `.git` is snapshotted to `run_dir/git`, outside the sandbox. Diffs, verification checkouts, commits and pushes use that snapshot with a throwaway index. | `workspace.py` |
| Host files overwritten through symlinks planted by code under test | Logs are written to a host-only directory; report files that are symlinks are ignored. | `verify.py`, `runners.py` |
| Faked verification | The agent can't choose commands: tests run with the detected or operator-given command, and the agent only names selectors, which are validated and shell-quoted. Checks run in a clean checkout of the exact tree that will be published, in a fresh sandbox. The regression test must fail with the source changes reverted. Tests that passed at baseline must still run. Test-config changes need an independent review. | `verify.py`, `runners.py` |
| A crashed, missing or malformed check read as success | Every check is PASS, FAIL or ERROR; only PASS counts. | `status.py`, `orchestrator.py`, `review.py` |
| Publishing something unverified | Dry run by default; `--pr` or `agent publish` is required to touch GitHub. Publishing requires PASS for the exact tree that was verified. `--force` allows only a draft PR, labeled unverified. | `issue_flow.py`, `cli.py` |

## Known gaps

- **`--no-docker` has no isolation.** Commands run as you, on your machine: they can
  read any file you can (including `.env`), use the network, and change files outside
  the run directory. Use it only on code and issues you trust.
- **Code under test can forge its own results.** Tests run the patch's code, so a
  malicious patch could write a fake report or patch the test runner. The fails-before
  check, the baseline comparison, the test-config review and human review make this
  harder, but they don't make it impossible. A green check is evidence, not proof.
- **Dependency installs run with network access**, before the network is cut, and run
  repository code (`setup.py`, npm install scripts) with access to the internet.
- **The reviewer is a model.** It can be persuaded by injected text in the diff, and
  for `needs review` findings it is the only gate unless you review the PR yourself.
- **Prompt-injection resistance is model-dependent.** The system prompt marks issue
  text, repository files and tool output as data, but that is a mitigation, not a boundary;
  the boundaries are the sandbox, the missing credentials and the publish gate.
- **Containers run as root** (inside the container) so package installs work.
- **`.gitattributes` from the working copy** applies to the host's `git add`; only filter
  drivers configured in the snapshot or your global git config can run.
