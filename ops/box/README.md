# Ojas GPU box: unattended operation

Goal: once a job is queued, it finishes and the box shuts down even if the Mac sleeps, closes or dies.

## Pieces (installed by `ops/box/install.sh`, run on the box)

| Piece | What it does |
|---|---|
| `ojas-resume` (systemd `ojas-resume.service`, every boot) | If `~/ojas-pending` names a chain script, starts it as unit `ojas-chain` with its own power-off cap (16 h). If nothing is pending, powers off after 4 minutes unless a session created `~/.ojas-stay` (`bin/ojas-box start` does). |
| `ojas-chain-done <dir> <branch> "<msg>"` | Last step of every chain: clears `~/ojas-pending` and powers off. If the box has a write deploy key for this repo (`~/.ssh/ojas-deploy`, optional, owner's decision), it first pushes results to a `results/...` branch (never main); without one, results stay on the box disk for the next session to pull. |
| `ojas-idle-guard` (timer, every 5 min) | Powers off after 30 minutes with the GPU and CPU idle. |
| `ojas-boot-cap` (timer) | Powers off 4 h after any boot without pending work. |
| AWS EventBridge `ojas-test-nightly-stop` | Stops the box at 02:00 Chicago. |
| AWS EventBridge `ojas-test-nightly-resume` | Starts the box at 02:10 Chicago. Enabled only while a chain is queued, so an interrupted chain resumes without the Mac. |
| CloudWatch `ojas-test-hung-stop` | Stops the box if status checks fail for 15 minutes. |

## Queue a chain

1. Put a resumable chain script on the box (each step leaves a marker and is skipped when done); it must
   end with `ojas-chain-done <results dir> results/<name> "<message>"`.
2. `bin/ojas-box queue /home/ubuntu/chains/<name>.sh` (absolute path on the box): writes `~/ojas-pending`, enables the nightly resume and starts
   the chain now.
3. Walk away. The box finishes and powers off; results are on its disk (and on the `results/<name>` branch if a deploy key is installed).
4. When done (or any time), `bin/ojas-box unqueue` clears the pending file and disables the nightly resume.

Chains must be safe to run again from the start: a power-off at any moment loses at most the step in
progress.

## Training rounds (from v1.3)

`bin/ojas-round start ops/box/rounds/<round>.env [type]` does the queueing above for a Soup round: it
switches the instance type (box stopped), copies the checkout to `~/ws-<name>`, writes
`~/chains/<name>.sh` and queues `ops/box/chains/soup-round.sh`. The env file names the data, the Soup
config, the baseline and `CAP_HOURS`, the round's money cap in box hours. See `scripts/soup/README.md`.

Proven 2027-01-01 on a CPU box: the chain failed its GPU preflight on purpose, wrote `cost.json`, and
`ojas-chain-done` powered the box off.

## Proven (2026-11-29)

A 3-step self-test chain was queued, the box was rebooted in the middle of step 2, `ojas-resume` restarted
the chain on boot, steps 2 and 3 completed, `ojas-chain-done` cleared the pending file and the box powered
itself off. Only the interrupted step was repeated.
