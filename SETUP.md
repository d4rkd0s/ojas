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

Check: `ojas --version` prints a version, and `ojas --tier` prints the model this machine will use.

## 4. First decision

```
ojas gate "Is water wet?"
echo "exit code: $?"
```

The first run downloads the model, about 100 to 300 MB, once. Then you get one line such as
`yes 0.81` or `Ambiguous Input (yes 0.55, no 0.45)`. Exit code 0 means it decided, 3 means it abstained.

**Early development (v0.1) notes:**
- On an Apple Silicon Mac you will see a warning that Ojas is using the untrained base model. That is
  expected; its answers are close to chance until the trained models ship.
- On Windows, Linux and Intel Macs, step 4 stops with `no GGUF for ...` until the v0.1.0 release
  publishes the trained models for automatic download. To try it before then, build a GGUF yourself
  with `scripts/export/export_gguf.py` (see [docs/USAGE.md](docs/USAGE.md)), or use an Apple Silicon Mac.

## 5. Try the three kinds of decision

```
ojas gate "Does this change touch the database? -def save(user): db.insert(user) +def save(user): cache.set(user)"
ojas label --pack change-type "Fix typo in the README install section"
ojas label --labels "bug,feature request,question" "The app crashes when I click save"
```

Check: each prints one answer with a confidence.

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
| Very slow | Use shorter input, or check `ojas --tier`; old PCs take about a second per decision |

More options and details: [docs/USAGE.md](docs/USAGE.md).
