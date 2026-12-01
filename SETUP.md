# Set up Ojas

Written so an AI coding agent (or a person) can follow it top to bottom. Each step says how to check it
worked. If you are an agent: run the steps, then tell your user what you did and show them step 5's output.

## 1. Get the code

```
git clone https://github.com/d4rkd0s/ojas
cd ojas
```

Check: `ls SETUP.md README.md` lists both files.

## 2. Make a virtual environment

Needs Python 3.10 or newer (`python3 --version`).

```
python3 -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
```

Check: `which python` (Windows: `where python`) points inside `.venv`.

## 3. Install for this machine

Pick one line:

| Machine | Command |
|---|---|
| Apple Silicon Mac (M-series) | `pip install -e '.[mlx]'` |
| Windows, Linux or Intel Mac | `pip install -e '.[cpu]'` |
| Old PC without AVX (pre-2011 Celeron, Atom) | see "Old CPUs" in [docs/USAGE.md](docs/USAGE.md) |

Not sure? Run `uname -m` (Mac/Linux). `arm64` on a Mac means Apple Silicon.

No clone needed if you only want the tool: `pip install "ojas[mlx] @ git+https://github.com/d4rkd0s/ojas@v1.2.1"`
(Apple Silicon) or `pip install "ojas[cpu] @ git+https://github.com/d4rkd0s/ojas@v1.2.1"` (everything else).

Check: `ojas --version` prints `ojas 1.1.0`, and `ojas --tier` prints the model this machine will use
(always `ojas-gate-mini`; MLX on Apple Silicon, llama.cpp elsewhere).

## 4. First decision

```
ojas gate "Is water wet?"
echo "exit code: $?"
```

The first run downloads the model once, with progress on the screen, from the v1.2.1 GitHub release:

| Machine | Download | Disk |
|---|---|---|
| Apple Silicon Mac (MLX) | 1.3 GB | 1.5 GB |
| Everything else (llama.cpp Q8_0) | 390 MB | 390 MB |
| Old PC without AVX (llama.cpp Q4_0) | 230 MB | 230 MB |

Files go to `~/.cache/ojas/models` (set `OJAS_HOME` to move it) and are checked against their sha256
before use. An interrupted download resumes where it stopped. To fetch ahead of time, run `ojas download`.
Then you get one line such as `yes 0.81` or `Ambiguous Input (yes 0.55, no 0.45)`. Exit code 0 means it
decided, 3 means it abstained.

v1.2.1 ships one model, `ojas-gate-mini`. The smaller `ojas-gate-nano` is held until the next trained release (2027) and does not
download; asking for it says so.

Offline machine: run `ojas download` on a connected one and copy `~/.cache/ojas/models` across, then
set `OJAS_OFFLINE=1` so Ojas never tries the network.

## 5. Try the three kinds of decision

```
ojas gate "Does this change touch the database? -def save(user): db.insert(user) +def save(user): cache.set(user)"
ojas label --pack change-type "Fix typo in the README install section"
ojas label --labels "bug,feature request,question" "The app crashes when I click save"
```

Check: each prints one answer with a confidence.

The usual way to pass a diff, log or file is to pipe it in and give the question as the argument. Ojas
reads the question, then a blank line, then what came through the pipe:

```
git diff | ojas gate "Does this change touch the database?"
ojas label --pack change-type "Fix login bug" < patch.diff
```

## 6. Give your AI agent the tools (optional)

Claude Code:

```
claude mcp add ojas -- "$(pwd)/.venv/bin/ojas" mcp
```

Other agents (Claude Desktop, Cursor and others) take this in their MCP config, with the full path to
`.venv/bin/ojas`:

```json
{ "mcpServers": { "ojas": { "command": "/full/path/to/ojas/.venv/bin/ojas", "args": ["mcp"] } } }
```

Check: restart the agent; it now lists the tools `gate` and `label`.

## How to use the answers

- **yes / no / a label, with a confidence from 0 to 1.** Higher is surer.
- **Ambiguous Input** means Ojas is not sure. Decide yourself, ask a person, or ask a bigger model.
  Never treat it as yes or no.
- Put the question first, then its context (a diff, a log, an issue). Keep it under about 500 tokens
  (roughly 350 words); longer input is cut down and gets slower and less accurate.
- Ojas answers technical yes/no and labelling questions. It does not write text, triage work, or pick
  which command to run.

## If something goes wrong

| Problem | Fix |
|---|---|
| `ojas: command not found` | Activate the venv again: `. .venv/bin/activate` |
| `pip` cannot build `llama-cpp-python` | Install a C compiler (Xcode Command Line Tools, build-essential, or Visual Studio Build Tools) and retry |
| `Illegal instruction` on an old PC | The CPU lacks AVX; follow "Old CPUs" in [docs/USAGE.md](docs/USAGE.md) |
| `could not download ...` or `failed its checksum` | Run the command again (it resumes); behind a firewall, fetch the URL the message prints into `~/.cache/ojas/models` by hand |
| Very slow | Use shorter input, or check `ojas --tier`; old PCs take about a second per decision |

More options and details: [docs/USAGE.md](docs/USAGE.md).
