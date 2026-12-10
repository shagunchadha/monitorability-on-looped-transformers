# Runbook: running the looped-model experiments on molab with Claude Code

**Goes with:** `pilot-spec-logit-monitor-looped.md` (what to measure). This file covers **how to run it** without losing data or sessions.
**Source of these rules:** lessons from the RLVR side-effects project (Olmo 3 on molab, Oct 2026), plus the Hugging Face backup rule.
**Version:** v1.7, 2026-12-10. Add new lessons to §10 as they happen.

---

## 1. Who does what

| Actor | Can do | Cannot do |
|---|---|---|
| **You** | Start a molab GPU session; click "Pair with an agent"; run the pairing command; set laptop power settings; approve Claude Code actions; decide go/no-go | — |
| **Claude Code** (local, in VS Code, paired) | Write scripts locally; send commands to the sandbox through the marimo-pair `execute-code.sh` route; upload code; launch jobs; check progress; run the non-GPU analysis locally by reading results **from Hugging Face** | **Re-pair itself.** A dead session needs you to create a new pairing token. Claude Code must stop and wait |
| **molab sandbox** | Run the GPU jobs; upload results to Hugging Face | Keep anything after the session ends. `/tmp` and installs are wiped |
| **Hugging Face (private dataset repo)** | The **only** store for anything produced on molab | — |

### Where data lives (FIXED)
- **Code and docs** go one way only: laptop → GitHub, and laptop → sandbox (upload).
- **Everything produced on molab** (generations, scores, probe features, logs, version-gate output, resume files) goes **sandbox → Hugging Face only**. Nothing is copied from the sandbox to the laptop directly.
- **Analysis** (no GPU) is done by Claude Code locally, reading from the Hugging Face repo into a git-ignored cache folder (`hf_cache/`). Analysis outputs (tables, figures) can be committed to GitHub.
- **Notebooks:** the pilot uses one notebook; the full run may use two notebooks in parallel. Each notebook has its own molab session, its own pairing and its own Claude Code session, and writes only to its own folder in the HF dataset repo (e.g. `nb1/`, `nb2/`), so uploads never collide. The split (by stage, or Set A vs Set B) is decided after the pilot. A notebook is only a shell for the sandbox; each new session is a fresh sandbox.
- **HF folders:** the pilot writes under `pilot/` (`--hf-prefix pilot`); the full run uses `nb1/` and `nb2/`.

---

## 2. One-time setup

1. **marimo-pair skill:** `npx skills add marimo-team/marimo-pair` (in a normal terminal, not inside Claude Code). Skip if `skills-lock.json` already lists it.
2. **uv on PATH** (PowerShell, per new terminal if not permanent): `$env:Path = "C:\Users\Admin\.local\bin;$env:Path"`
3. **Hugging Face** (the token is needed **only** to write results; the models and datasets used here are public and need no token to read):
   - Create a **private** dataset repo for run outputs, e.g. `Shagsc/monitorability-on-looped-transformers`.
   - Create a **fine-grained** token with write access to **that repo only**. Keep it in a local file outside the git repo (e.g. `E:\ShagunChadha\REDARC\.secrets\molab-write-monitorability.txt`).
   - Getting it onto the sandbox: at the start of each session Claude Code writes it to `/tmp/.hf_token` (chmod 600) through the pairing route, without printing it. **Never** paste the token into a notebook cell or into code, because molab notebooks are public but undiscoverable: anyone with the link can read the source.
   - Local analysis reads the Hugging Face repo with the same token file.
4. **GitHub repo** for code, specs and small result files. Add `.gitattributes`, because `core.autocrlf` is on in your Windows checkout:
   ```
   *.sh    text eol=lf
   *.py    text eol=lf
   *.md    text eol=lf
   *.yaml  text eol=lf
   *.yml   text eol=lf
   *.txt   text eol=lf
   *.sha256 text eol=lf
   *.json  -text
   *.jsonl -text
   *.csv   -text
   ```
5. **Check your molab credits and plan.** The full run needs about 45–75 GPU-hours (spec §8). Find any quota limit before the run, not mid-run.
6. **Pin everything:** model checkpoints by Hugging Face commit SHA (never `main`, which can move), the MonitorBench commit (spec §3.1), and a fully pinned `requirements_pinned.txt` built after the version check in §5 passes.

---

## 3. Before every session (checklist)

- [ ] Laptop **plugged in**. Sleep set to **Never**. "When I close the lid" set to **Do nothing** for both battery and plugged in (Control Panel → Power Options; needs "Change settings that are currently unavailable"). Laptop on a hard surface with airflow.
- [ ] molab notebook open in the browser; **start a GPU session**; keep the tab open.
- [ ] **Do not** click the notebook's run-all button and **do not** edit any cell. marimo is reactive: editing or running a cell re-runs everything downstream. The notebook is only a shell for the sandbox; all real work runs as scripts.
- [ ] Notebook menu → **Pair with an agent** → copy the command and token (a new one every session; old tokens are dead).
- [ ] If Claude Code is open from an earlier session, `/exit` it. Each run gets a **fresh** Claude Code session, because the old one has stale context and a dead pairing.
- [ ] In PowerShell, in the project folder: `claude "$(uvx marimo@latest pair prompt --url <URL_FROM_DIALOG> --with-token --claude)"`, then paste the token using the copy icon (don't retype the masked text).
- [ ] Claude Code in **manual mode** (Shift+Tab) until the version gate passes and the model is loading. Auto mode only after that.
- [ ] For routine work (checks, copying, monitoring) use a cheaper model via `/model`. Keep the strongest model for writing scripts and debugging.

---

## 4. Rules for Claude Code (paste this block at the top of every run prompt)

```
RULES (from RUNBOOK-molab-claude-code.md; follow all, ask if one conflicts with the task)

Environment
- Never run or edit notebook cells. Use the marimo-pair execute-code.sh route only.
- Work in a NEW venv under /tmp on the sandbox, built from requirements_pinned.txt. Launch every Python process with PYTHONPATH cleared: env -u PYTHONPATH ...
- Before loading any model, run the version gate (scripts/version_gate.py): it prints GPU name, driver, CUDA, torch, vllm, transformers, huggingface-hub, and aborts on any mismatch with the pins. Save its output to the run's results folder. If installing anything would change a pinned version, STOP and report.
- Load models only at the pinned SHAs in docs/model_pins.md. Confirm the SHA from the run log.

Files
- Upload repo files byte-exact (binary copy, no line-ending conversion). On the sandbox run sha256sum -c MANIFEST.sha256 and save the output. If it fails, STOP.
- Never change anything marked FIXED in the spec. Never edit files listed in MANIFEST.sha256.

Running
- Launch jobs detached so they survive a disconnect: nohup setsid env -u PYTHONPATH <venv>/bin/python <script> ... > <log> 2>&1 &
- Jobs must be resumable: output in shards (one per model x set x depth x condition), flushed every 50 prompts; on start, skip completed shards. Never re-sample or overwrite a finished row.
- Do not wait inside a single execute-code call for long; the server cuts long calls off. Between checks, wait with ONE local timer, not a background polling loop (local monitors were killed for low memory before).

Saving (Hugging Face is the ONLY store; the sandbox can be wiped at any time)
- Never copy anything produced on the sandbox to this laptop. All outputs go sandbox -> private HF dataset repo.
- The run script writes everything into /tmp/run_out/<run_name>/ and starts huggingface_hub.CommitScheduler(repo_id=<repo>, repo_type="dataset", folder_path="/tmp/run_out/<run_name>", path_in_repo="<run_name>", every=5, token=<read from /tmp/.hf_token>) at startup, so changed files are pushed every 5 minutes. It also calls scheduler.trigger() after every completed shard, and stops the scheduler (which does a final push) on exit.
- Shard files are append-only JSONL flushed every 50 prompts, so a push never contains a half-written row.
- On resume, the script first downloads <run_name>/ from HF into /tmp/run_out/ and skips completed shards.
- HF_TOKEN: read only from /tmp/.hf_token (chmod 600). Never print it, log it, or write it into the notebook or any code.
- For analysis, read from the HF repo into hf_cache/ (git-ignored), never from the sandbox.

Monitoring
- Check the run about every 20-25 minutes with ONE cheap command (process alive, last log lines, shard count, GPU memory, time of last successful HF push). This also keeps the sandbox from hitting the 90-minute idle shutdown. Read the answer in the terminal only; do not save sandbox output to local files.
- If the sandbox stops responding: retry once after 2 minutes (model loading can cause transient timeouts). If it still fails, STOP, tell me, and wait for me to re-pair. Do not try to repair the pairing.

Reporting
- Run reports contain operational numbers only: rows per shard, status counts (valid, truncated, no_answer, degenerate), token min/median/max, throughput, elapsed time, anomalies, last HF upload time. Analysis happens in a separate step.
- No git commit or push unless the prompt says so. Never force-push. Never move tags.
```

---

## 5. Smoke tests: within the first 15 minutes of every launch

Claude Code runs these and reports pass/fail for each. **Any fail → kill the job and report. Do not "fix and continue" silently.**

1. **Pairing alive:** a trivial command (`python -c "print(1)"`) returns.
2. **Version gate** passed, with output saved.
3. **Model SHA** in the log matches `docs/model_pins.md`.
4. **Process alive:** `pgrep -af <script>` shows it.
5. **Log advancing:** two reads about 2 minutes apart show new lines.
6. **GPU in use:** `nvidia-smi` shows memory allocated by the job.
7. **First shard written** with all the per-response fields from spec §10, and 3 sample responses that parse (answer extracted, flags set).
8. **HF saving works:** within 6 minutes of the first shard being written, it appears in the HF dataset repo. Check by listing the repo files from the sandbox and comparing the file's sha256 on the sandbox with the hash HF reports (`HfApi().get_paths_info(..., expand=True)` returns the LFS sha256).
9. **Resume works:** on the pilot only, kill the job after the first shard, restart it, and confirm it re-downloads from HF and skips the finished shard.
10. **Throughput** reported in tokens/s, for comparison with the spec §8 estimate.
11. **Disk:** `df -h /tmp` shows enough room for the model weights plus outputs (the 2.6B model is about 5 GB; the 27B judge about 54 GB).

---

## 6. Monitoring template (what each check-in reports)

```
[check HH:MM] alive=yes | shards done X/Y | current shard <name> rows N | last log line "<...>" | GPU mem G GB | last HF push HH:MM (ok) | anomalies: none
```

If two consecutive check-ins show no progress, or the last HF push is more than 15 minutes old, flag it immediately. **Worst-case loss if the sandbox dies: about 5 minutes of generation** (since the last push). If only the laptop closes, nothing is lost: the job and the pushes run on the sandbox.

---

## 7. If the session dies

1. Claude Code reports where it stopped (last completed shard and last HF upload) and **waits**.
2. You start a new molab GPU session, click **Pair with an agent**, and give Claude Code the new URL and token in the **same** Claude Code session (its context of the run is useful here):
   ```
   molab is back with a new session. New pairing details: <paste>. Use these, not the old URL or token. Fresh sandbox: write the HF token to /tmp/.hf_token, rebuild the venv, re-upload the code byte-exact, verify the manifest, and restart the run script, which downloads completed shards from HF and resumes. Do not re-sample finished rows. Report what was lost, if anything (rows after the last HF push).
   ```
3. Resuming skips every shard already complete on HF. A partly written shard resumes from its last complete row.

---

## 8. End of a run

1. The script's final push happens on exit. Confirm on HF that every shard is present, and compare sha256 for each against the sandbox copy before the session ends.
2. Verify row counts per shard against the expected counts.
3. On HF, alongside the outputs: logs, the version-gate output, `pip freeze`, the run order, the resume file, and the exact command used.
4. Operational run report (§4 Reporting).
5. Nothing from the sandbox goes into the GitHub repo. Commit only code, docs, and later the analysis tables and figures.
6. **Restore laptop sleep and lid settings** when you're done for the day.

---

## 9. Project-specific notes (looped-model experiments)

- **vLLM on molab's GPU:** the RTX Pro 6000 is a Blackwell card, which needs a recent vLLM, torch and CUDA. The first session's first job is to find a vLLM version that (a) runs on this GPU and (b) runs Ouro with `hf_overrides={"total_ut_steps": T}` as in MonitorBench `pipeline/generation/run.py`. Then freeze it into `requirements_pinned.txt`. If no version does both, stop and report; the spec would need a different engine.
- **Ouro in HF (for the probe):** needs `trust_remote_code=True` at a pinned SHA. Verify the per-loop hook (spec §6.5) before any probe work.
- **Judge model (27B):** run judging as a **separate stage** after the generation model is unloaded, so the two don't compete for GPU memory.
- **Batching:** when sampling in batches, the random stream belongs to the batch. Fix batch composition and order in the run order file and record it, so a resumed run gives the same batches.
- **One run, one session:** pilot, Set A, Set B and judging each get their own molab session and fresh Claude Code session where practical. A 12-hour session cap applies, plus a 90-minute idle shutdown. In the full run, two notebooks may run in parallel, each with its own session, pairing, Claude Code session and HF folder (§1).

---

## 9b. molab's use restrictions: one open risk

molab's restrictions page (checked 2026-12-10) lists "using notebooks for non-interactive jobs" among the things that can get a notebook terminated without warning, along with remote control such as SSH and bypassing the marimo editor. A long, detached batch generation run driven by an agent is close to that description, even through the officially supported marimo pair route. The page says nothing about downloading outputs, background processes, or multiple sessions. **Decision (2026-12-10, author):** proceed on molab through marimo pair, the agent route molab itself offers, as in the RLVR project. Each session is started and paired by the author; Claude Code only works inside a session the author opened. **If molab warns, throttles or terminates a notebook, stop and move the remaining runs to paid GPU compute.** Do not try to work around an enforcement action. Optionally, email contact@marimo.io to confirm this use is fine.

---

## 10. Known failure modes (from the RLVR project)

| What happened | Rule that prevents it |
|---|---|
| Sandbox wiped mid-project; the repo copy was the only survivor | Everything pushed to HF every 5 minutes and at each shard end; resume from HF (§4, §7) |
| Session shut down after 90 minutes idle | Check-in every 20–25 min; keep the molab tab open (§4, §3) |
| Local background polling monitors killed for low memory | One local timer between checks, no polling loops (§4) |
| Long waits inside one execute-code call got cut off | Short calls only; wait locally (§4) |
| Transient timeout while the model loaded | Retry once after 2 minutes before declaring the session dead (§4) |
| Editing a notebook cell could re-launch the whole sweep | Never touch notebook cells; run scripts (§3, §4) |
| Line endings changed by Windows checkout broke the manifest | `.gitattributes` + byte-exact upload + sha256 check (§2, §4) |
| Model loaded from `main`, which can change | Pin SHAs; confirm from the log (§2, §4) |
| Package drift between runs | Pinned venv + version gate + saved freeze (§4) |
| Claude Code cannot re-pair a dead session | It stops and waits for you (§1, §7) |
| Laptop sleep killed the local side mid-run | Power settings in §3; jobs detached on the sandbox |
| Batched sampling changed which random numbers each prompt got | Fixed batch composition and order (§9) |

---

## 11. Change log

| Date | Change |
|---|---|
| 2026-12-10 | v1 |
| 2026-12-10 | v1.1: HF is the only store for molab outputs (no local copies); CommitScheduler every 5 min; one notebook; token scope; resume test; molab restriction note (§9b) |
| 2026-12-10 | v1.2: §9b decision recorded (proceed on molab; switch to paid compute if molab objects) |
| 2026-12-10 | v1.3: repo names set to `monitorability-on-looped-transformers` (GitHub and HF dataset `Shagsc/monitorability-on-looped-transformers`) |
| 2026-12-10 | v1.4: token file path set to E:\ShagunChadha\REDARC\.secrets\molab-write-monitorability.txt |
| 2026-12-10 | v1.5: header version updated; one token for both molab and local analysis |
| 2026-12-10 | v1.6: `.gitattributes` adds LF rules for `*.yaml`, `*.yml`, `*.txt`, `*.sha256`; pilot on one notebook, full run may use two in parallel, each with its own session and HF folder (§1, §9); change-log rows put in version order |
| 2026-12-10 | v1.7: HF folders set: pilot under `pilot/` (`--hf-prefix pilot`), full run under `nb1/` and `nb2/` (§1) |
