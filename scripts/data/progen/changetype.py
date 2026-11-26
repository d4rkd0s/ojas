# SPDX-License-Identifier: CC0-1.0
"""Program-labelled change-type items (pack change-type): a commit message plus a unified diff whose
label follows from the diff by construction.

- docs: only Markdown/reST/AsciiDoc or docs/ files, or comment/docstring-only edits in source;
- test: only test files;
- build: Dockerfile, Makefile, CI pipeline files, dependency manifests or lockfiles;
- refactor: behaviour-identical restructuring (rename a local variable, rename a private helper and its
  call sites, extract a literal into a named constant);
- perf: same behaviour, less work (cache, hoist work out of a loop, set membership, batch queries,
  preallocation, parallel awaits);
- security: escaping, parameterised SQL, secrets moved to the environment, TLS verification, safe
  YAML loading, no shell interpolation, path checks, cookie flags;
- bugfix: corrects wrong behaviour (off-by-one, missing None/await, wrong variable, defer before
  error check, mutable default);
- feature: adds a new endpoint, option or exported function;
- chore: .gitignore, .editorconfig, version string, CODEOWNERS, licence year, stray files.
Most commit messages do not name the label (message groups 0-3); group 4 uses a conventional-commit
prefix that does.
"""

from __future__ import annotations

import random

from .base import Names, case, file_diff, plural
from .code import Gen, edit_comment, make_module, module_diff, rename_local, src_path
from .fam_files import content_pair, path_of

LABELS = ["feature", "bugfix", "refactor", "docs", "test", "build", "chore", "perf", "security"]
LABEL_WORDS = {"feature": "feat", "bugfix": "fix", "refactor": "refactor", "docs": "docs", "test": "test",
               "build": "build", "chore": "chore", "perf": "perf", "security": "security"}

GENERIC = [
    ["Update {mod}", "Changes to {x} handling", "Address review comments", "{ticket}", "Rework {mod} a little"],
    ["{ticket}: follow-up", "Small {x} changes", "WIP {x}", "Misc updates", "Apply suggestions from code review"],
]


def _slots(rng: random.Random, n: Names) -> dict:
    x = n.noun()
    return {"x": x, "xs": plural(x), "X": case([x], "pascal"), "k": n.noun(), "K": n.noun().upper(),
            "fn": n.ident("snake"), "fnc": n.ident("camel"), "FN": n.ident("pascal"), "a": n.noun() + "_id",
            "ac": n.noun() + "Id", "n": str(rng.choice([16, 32, 64, 128, 256, 1024])), "h": n.ident("snake"),
            "h2": n.ident("snake"), "mod": n.noun(), "ticket": f"{rng.choice(['PROJ', 'CORE', 'OPS', 'WEB'])}-{rng.randint(10, 9999)}",
            "ver": f"{rng.randint(1, 5)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}", "pkg": n.noun(),
            "secret": "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(24))}


def fill(t: str, s: dict) -> str:
    for k in sorted(s, key=len, reverse=True):
        t = t.replace("@" + k + "@", s[k])
    return t


# Snippet pairs: (lang, before, after, [messages group 0], [messages group 1]). @slot@ placeholders.
SNIPPETS = {
    "perf": [
        ("py", "def @fn@(@a@):\n    rows = db.query(\"@xs@\", @a@)\n    return [r.value for r in rows]\n",
         "@functools.lru_cache(maxsize=@n@)\ndef @fn@(@a@):\n    rows = db.query(\"@xs@\", @a@)\n    return [r.value for r in rows]\n",
         ["Cache @x@ query results", "Avoid querying @xs@ on every call"], ["Memoize @fn@", "Make repeated @x@ lookups cheap"]),
        ("py", "def @fn@(lines):\n    out = []\n    for line in lines:\n        pattern = re.compile(r\"@k@=(\\d+)\")\n        m = pattern.search(line)\n        if m:\n            out.append(int(m.group(1)))\n    return out\n",
         "def @fn@(lines):\n    out = []\n    pattern = re.compile(r\"@k@=(\\d+)\")\n    for line in lines:\n        m = pattern.search(line)\n        if m:\n            out.append(int(m.group(1)))\n    return out\n",
         ["Compile the @k@ pattern once", "Do not rebuild the regex per line"], ["Speed up @fn@ on big logs", "Hoist pattern out of the loop"]),
        ("py", "def @fn@(ids, @xs@):\n    allowed = [r.id for r in @xs@]\n    return [i for i in ids if i in allowed]\n",
         "def @fn@(ids, @xs@):\n    allowed = {r.id for r in @xs@}\n    return [i for i in ids if i in allowed]\n",
         ["Use a set for @x@ membership checks", "Faster id filtering in @fn@"], ["Make @fn@ linear instead of quadratic", "Cheaper lookups in @fn@"]),
        ("py", "def @fn@(ids):\n    rows = []\n    for i in ids:\n        rows.append(db.get_@x@(i))\n    return rows\n",
         "def @fn@(ids):\n    return db.get_@x@_many(ids)\n",
         ["Fetch @xs@ in one query", "Avoid one query per @x@"], ["Batch @x@ loading in @fn@", "Cut round trips when loading @xs@"]),
        ("js", "export function @fnc@(@ac@) {\n  return expensive@X@(@ac@);\n}\n",
         "const @fnc@Cache = new Map();\n\nexport function @fnc@(@ac@) {\n  if (!@fnc@Cache.has(@ac@)) {\n    @fnc@Cache.set(@ac@, expensive@X@(@ac@));\n  }\n  return @fnc@Cache.get(@ac@);\n}\n",
         ["Cache @x@ computation per id", "Avoid recomputing @x@"], ["Memoize @fnc@", "Make repeated @fnc@ calls cheap"]),
        ("js", "export function @fnc@(ids, @xs@) {\n  const allowed = @xs@.map((r) => r.id);\n  return ids.filter((id) => allowed.includes(id));\n}\n",
         "export function @fnc@(ids, @xs@) {\n  const allowed = new Set(@xs@.map((r) => r.id));\n  return ids.filter((id) => allowed.has(id));\n}\n",
         ["Use a Set for @x@ ids", "Faster filtering in @fnc@"], ["Avoid quadratic includes() in @fnc@", "Cheaper @x@ id checks"]),
        ("js", "export async function @fnc@(ids) {\n  const out = [];\n  for (const id of ids) {\n    out.push(await fetch@X@(id));\n  }\n  return out;\n}\n",
         "export async function @fnc@(ids) {\n  return Promise.all(ids.map((id) => fetch@X@(id)));\n}\n",
         ["Fetch @xs@ concurrently", "Do not await @xs@ one by one"], ["Load @xs@ in parallel", "Cut wall time of @fnc@"]),
        ("go", "func @FN@(items []string) []string {\n\tout := []string{}\n\tfor _, it := range items {\n\t\tout = append(out, strings.ToLower(it))\n\t}\n\treturn out\n}\n",
         "func @FN@(items []string) []string {\n\tout := make([]string, 0, len(items))\n\tfor _, it := range items {\n\t\tout = append(out, strings.ToLower(it))\n\t}\n\treturn out\n}\n",
         ["Preallocate the @x@ slice", "Fewer allocations in @FN@"], ["Size the output slice up front", "Avoid slice regrowth in @FN@"]),
        ("go", "func @FN@(lines []string) []string {\n\tvar out []string\n\tfor _, l := range lines {\n\t\tre := regexp.MustCompile(`@k@=(\\d+)`)\n\t\tif m := re.FindStringSubmatch(l); m != nil {\n\t\t\tout = append(out, m[1])\n\t\t}\n\t}\n\treturn out\n}\n",
         "var @k@Re = regexp.MustCompile(`@k@=(\\d+)`)\n\nfunc @FN@(lines []string) []string {\n\tvar out []string\n\tfor _, l := range lines {\n\t\tif m := @k@Re.FindStringSubmatch(l); m != nil {\n\t\t\tout = append(out, m[1])\n\t\t}\n\t}\n\treturn out\n}\n",
         ["Compile the @k@ regexp once", "Do not compile a regexp per line"], ["Speed up @FN@", "Hoist regexp out of the loop"]),
    ],
    "security": [
        ("py", "def @fn@(@x@):\n    return f\"<li>{@x@.name}</li>\"\n", "def @fn@(@x@):\n    return f\"<li>{html.escape(@x@.name)}</li>\"\n",
         ["Escape @x@ name before rendering", "Do not render raw @x@ names"], ["Prevent markup injection via @x@ name", "Encode @x@ names in list items"]),
        ("py", "def @fn@(cur, @a@):\n    cur.execute(f\"SELECT * FROM @xs@ WHERE id = {@a@}\")\n    return cur.fetchone()\n",
         "def @fn@(cur, @a@):\n    cur.execute(\"SELECT * FROM @xs@ WHERE id = %s\", (@a@,))\n    return cur.fetchone()\n",
         ["Stop interpolating @x@ id into SQL", "Pass @x@ id as a query parameter"], ["Use bound parameters in @fn@", "No string-built SQL in @fn@"]),
        ("py", "@K@_API_KEY = \"sk_live_@secret@\"\n\n\ndef @fn@():\n    return Client(api_key=@K@_API_KEY)\n",
         "@K@_API_KEY = os.environ[\"@K@_API_KEY\"]\n\n\ndef @fn@():\n    return Client(api_key=@K@_API_KEY)\n",
         ["Load @K@ API key from the environment", "Remove hardcoded @K@ key"], ["Read @K@ key from env", "Keep the @K@ key out of the repo"]),
        ("py", "def @fn@(path):\n    with open(path) as f:\n        return yaml.load(f, Loader=yaml.Loader)\n",
         "def @fn@(path):\n    with open(path) as f:\n        return yaml.safe_load(f)\n",
         ["Use safe_load for @x@ YAML", "Do not construct objects from @x@ YAML"], ["Load @x@ config with the safe loader", "Restrict YAML tags in @fn@"]),
        ("py", "def @fn@(url):\n    return requests.get(url, timeout=10, verify=False)\n",
         "def @fn@(url):\n    return requests.get(url, timeout=10, verify=True)\n",
         ["Verify TLS certificates for @x@ client", "Turn certificate checks back on"], ["Check server certs in @fn@", "Require valid TLS for @x@ calls"]),
        ("py", "def @fn@(name):\n    path = os.path.join(UPLOAD_DIR, name)\n    return open(path, \"rb\").read()\n",
         "def @fn@(name):\n    path = os.path.realpath(os.path.join(UPLOAD_DIR, name))\n    if not path.startswith(UPLOAD_DIR + os.sep):\n        raise PermissionError(name)\n    return open(path, \"rb\").read()\n",
         ["Keep @x@ downloads inside the upload dir", "Reject ../ in @x@ names"], ["Validate @x@ path in @fn@", "Block path traversal in downloads"]),
        ("py", "def @fn@(name):\n    subprocess.run(f\"convert {name} out.png\", shell=True, check=True)\n",
         "def @fn@(name):\n    subprocess.run([\"convert\", name, \"out.png\"], check=True)\n",
         ["Do not pass @x@ names through a shell", "Call convert without a shell"], ["Avoid shell=True in @fn@", "Pass arguments as a list in @fn@"]),
        ("js", "export function @fnc@(el, @x@) {\n  el.innerHTML = @x@.name;\n}\n", "export function @fnc@(el, @x@) {\n  el.textContent = @x@.name;\n}\n",
         ["Render @x@ name as text", "Do not inject @x@ name as HTML"], ["Use textContent in @fnc@", "Stop using innerHTML for @x@ names"]),
        ("js", "export function @fnc@(db, id) {\n  return db.query(`SELECT * FROM @xs@ WHERE id = ${id}`);\n}\n",
         "export function @fnc@(db, id) {\n  return db.query('SELECT * FROM @xs@ WHERE id = $1', [id]);\n}\n",
         ["Parameterise the @x@ query", "Do not build @x@ SQL from strings"], ["Use placeholders in @fnc@", "Bind id in @x@ lookup"]),
        ("js", "export function @fnc@(res, sid) {\n  res.cookie('sid', sid);\n}\n",
         "export function @fnc@(res, sid) {\n  res.cookie('sid', sid, { httpOnly: true, secure: true, sameSite: 'strict' });\n}\n",
         ["Set httpOnly and secure on the session cookie", "Harden sid cookie flags"], ["Mark session cookie strict", "Keep sid away from scripts"]),
        ("go", "func @FN@() *http.Client {\n\ttr := &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}\n\treturn &http.Client{Transport: tr}\n}\n",
         "func @FN@() *http.Client {\n\ttr := &http.Transport{TLSClientConfig: &tls.Config{MinVersion: tls.VersionTLS12}}\n\treturn &http.Client{Transport: tr}\n}\n",
         ["Verify certificates in the @x@ client", "Drop InsecureSkipVerify"], ["Require TLS 1.2 and valid certs", "Check server certs in @FN@"]),
        ("go", "func @FN@(name string) error {\n\treturn exec.Command(\"sh\", \"-c\", \"convert \"+name+\" out.png\").Run()\n}\n",
         "func @FN@(name string) error {\n\treturn exec.Command(\"convert\", name, \"out.png\").Run()\n}\n",
         ["Do not run convert through sh", "Pass @x@ name as an argument"], ["No shell in @FN@", "Avoid command injection in @FN@"]),
    ],
    "bugfix": [
        ("py", "def @fn@(@xs@):\n    out = []\n    for i in range(len(@xs@) - 1):\n        out.append(@xs@[i].id)\n    return out\n",
         "def @fn@(@xs@):\n    out = []\n    for i in range(len(@xs@)):\n        out.append(@xs@[i].id)\n    return out\n",
         ["Last @x@ was skipped in @fn@", "Include the final @x@"], ["@fn@ dropped one @x@", "Export every @x@, not all but one"]),
        ("py", "def @fn@(@x@):\n    return @x@.@k@.strip()\n", "def @fn@(@x@):\n    if @x@.@k@ is None:\n        return \"\"\n    return @x@.@k@.strip()\n",
         ["Handle @x@ without a @k@", "Avoid crash when @k@ is missing"], ["@fn@ raised on empty @k@", "Return empty string for missing @k@"]),
        ("py", "def @fn@(items):\n    total = 0\n    for item in items:\n        total += item.price\n    return total\n",
         "def @fn@(items):\n    total = 0\n    for item in items:\n        total += item.price * item.quantity\n    return total\n",
         ["Totals ignored quantity", "Multiply price by quantity in @fn@"], ["@fn@ undercounted multi-unit lines", "Count every unit in @fn@"]),
        ("py", "def @fn@(@x@, seen=[]):\n    seen.append(@x@)\n    return len(seen)\n",
         "def @fn@(@x@, seen=None):\n    if seen is None:\n        seen = []\n    seen.append(@x@)\n    return len(seen)\n",
         ["@fn@ leaked state between calls", "Do not share the default list"], ["Use None default in @fn@", "Each call gets its own seen list"]),
        ("py", "def @fn@(total, count):\n    return total / count\n", "def @fn@(total, count):\n    if count == 0:\n        return 0.0\n    return total / count\n",
         ["Average of zero @xs@ crashed", "Guard division in @fn@"], ["@fn@ raised ZeroDivisionError", "Return 0 when there are no @xs@"]),
        ("js", "export async function @fnc@(id) {\n  const @x@ = load@X@(id);\n  return @x@.name;\n}\n",
         "export async function @fnc@(id) {\n  const @x@ = await load@X@(id);\n  return @x@.name;\n}\n",
         ["Wait for @x@ before reading it", "@fnc@ returned undefined"], ["Add missing await in @fnc@", "Read name from the loaded @x@"]),
        ("js", "export function @fnc@(@xs@) {\n  for (let i = 0; i <= @xs@.length; i++) {\n    render(@xs@[i]);\n  }\n}\n",
         "export function @fnc@(@xs@) {\n  for (let i = 0; i < @xs@.length; i++) {\n    render(@xs@[i]);\n  }\n}\n",
         ["Stop rendering past the last @x@", "@fnc@ rendered undefined"], ["Loop bound in @fnc@ was one too far", "No extra render call at the end"]),
        ("js", "export function @fnc@(list) {\n  if (list.length = 0) {\n    return 'empty';\n  }\n  return list.join(', ');\n}\n",
         "export function @fnc@(list) {\n  if (list.length === 0) {\n    return 'empty';\n  }\n  return list.join(', ');\n}\n",
         ["@fnc@ cleared the list it was checking", "Compare length instead of assigning"], ["Empty check in @fnc@ was an assignment", "Keep @xs@ in @fnc@ output"]),
        ("go", "func @FN@(path string) error {\n\tf, err := os.Open(path)\n\tdefer f.Close()\n\tif err != nil {\n\t\treturn err\n\t}\n\treturn parse(f)\n}\n",
         "func @FN@(path string) error {\n\tf, err := os.Open(path)\n\tif err != nil {\n\t\treturn err\n\t}\n\tdefer f.Close()\n\treturn parse(f)\n}\n",
         ["Close the file only after a successful open", "@FN@ panicked on missing file"], ["Check err before defer in @FN@", "Nil file was closed in @FN@"]),
        ("go", "func @FN@(xs []int) int {\n\tsum := 0\n\tfor i := 0; i <= len(xs)-1; i++ {\n\t\tsum += xs[i]\n\t}\n\treturn sum / len(xs)\n}\n",
         "func @FN@(xs []int) int {\n\tif len(xs) == 0 {\n\t\treturn 0\n\t}\n\tsum := 0\n\tfor i := 0; i <= len(xs)-1; i++ {\n\t\tsum += xs[i]\n\t}\n\treturn sum / len(xs)\n}\n",
         ["@FN@ divided by zero on empty input", "Handle empty slice in @FN@"], ["Return 0 for no @xs@", "Guard empty input in @FN@"]),
    ],
    "feature": [
        ("py", "@app.route(\"/api/@xs@/<int:@a@>\")\ndef get_@x@(@a@):\n    return jsonify(@X@.query.get_or_404(@a@).to_dict())\n",
         "@app.route(\"/api/@xs@/<int:@a@>\")\ndef get_@x@(@a@):\n    return jsonify(@X@.query.get_or_404(@a@).to_dict())\n\n\n@app.route(\"/api/@xs@/<int:@a@>/archive\", methods=[\"POST\"])\ndef archive_@x@(@a@):\n    @x@ = @X@.query.get_or_404(@a@)\n    @x@.archived = True\n    db.session.commit()\n    return jsonify(@x@.to_dict()), 200\n",
         ["Allow archiving @xs@", "Add archive endpoint for @xs@"], ["Users can archive a @x@", "POST /api/@xs@/<id>/archive"]),
        ("py", "def main(argv=None):\n    parser = argparse.ArgumentParser()\n    parser.add_argument(\"path\")\n    args = parser.parse_args(argv)\n    run(args.path)\n",
         "def main(argv=None):\n    parser = argparse.ArgumentParser()\n    parser.add_argument(\"path\")\n    parser.add_argument(\"--@k@\", type=int, default=None, help=\"only process this many @xs@\")\n    args = parser.parse_args(argv)\n    run(args.path, limit=args.@k@)\n",
         ["Add --@k@ option", "Let users cap the number of @xs@"], ["New CLI flag to limit @xs@", "Support a @k@ limit on the command line"]),
        ("py", "def export_@xs@_json(rows):\n    return json.dumps([r.to_dict() for r in rows])\n",
         "def export_@xs@_json(rows):\n    return json.dumps([r.to_dict() for r in rows])\n\n\ndef export_@xs@_csv(rows):\n    buf = io.StringIO()\n    writer = csv.DictWriter(buf, fieldnames=FIELDS)\n    writer.writeheader()\n    for r in rows:\n        writer.writerow(r.to_dict())\n    return buf.getvalue()\n",
         ["Allow exporting @xs@ as CSV", "CSV export for @xs@"], ["Download @xs@ as a spreadsheet", "Add a CSV writer for @xs@"]),
        ("js", "router.get('/@xs@/:id', get@X@);\n", "router.get('/@xs@/:id', get@X@);\nrouter.post('/@xs@/:id/archive', archive@X@);\n\nasync function archive@X@(req, res) {\n  const @x@ = await @X@.findByPk(req.params.id);\n  await @x@.update({ archived: true });\n  res.json(@x@);\n}\n",
         ["Allow archiving @xs@", "Archive route for @xs@"], ["Users can archive a @x@", "POST /@xs@/:id/archive"]),
        ("js", "export function format@X@(@x@) {\n  return `${@x@.name}`;\n}\n",
         "export function format@X@(@x@) {\n  return `${@x@.name}`;\n}\n\nexport function format@X@List(@xs@, { separator = ', ' } = {}) {\n  return @xs@.map(format@X@).join(separator);\n}\n",
         ["Format a list of @xs@", "Add format@X@List helper"], ["Support custom separators for @x@ lists", "Expose list formatting for @xs@"]),
        ("go", "func (h *Handler) Routes(mux *http.ServeMux) {\n\tmux.HandleFunc(\"/api/@xs@\", h.List@X@)\n}\n",
         "func (h *Handler) Routes(mux *http.ServeMux) {\n\tmux.HandleFunc(\"/api/@xs@\", h.List@X@)\n\tmux.HandleFunc(\"/api/@xs@/archive\", h.Archive@X@)\n}\n\nfunc (h *Handler) Archive@X@(w http.ResponseWriter, r *http.Request) {\n\tid := r.URL.Query().Get(\"id\")\n\tif err := h.store.Archive(r.Context(), id); err != nil {\n\t\thttp.Error(w, err.Error(), http.StatusInternalServerError)\n\t\treturn\n\t}\n\tw.WriteHeader(http.StatusNoContent)\n}\n",
         ["Allow archiving @xs@", "Archive endpoint for @xs@"], ["Users can archive a @x@", "New /api/@xs@/archive handler"]),
    ],
    "refactor": [
        ("py", "def _@h@(value):\n    return value.strip().lower()\n\n\ndef @fn@(@xs@):\n    return [_@h@(x) for x in @xs@]\n",
         "def _@h2@(value):\n    return value.strip().lower()\n\n\ndef @fn@(@xs@):\n    return [_@h2@(x) for x in @xs@]\n",
         ["Rename _@h@ to _@h2@", "Clearer helper name in @x@ module"], ["Tidy up helper naming", "Make @fn@ easier to read"]),
        ("js", "function @h@(value) {\n  return value.trim().toLowerCase();\n}\n\nexport function @fnc@(@xs@) {\n  return @xs@.map(@h@);\n}\n",
         "function @h2@(value) {\n  return value.trim().toLowerCase();\n}\n\nexport function @fnc@(@xs@) {\n  return @xs@.map(@h2@);\n}\n",
         ["Rename @h@ helper", "Clearer helper name for @xs@"], ["Tidy up @fnc@", "Better naming in @x@ module"]),
    ],
}


def _msgs(group: int, label: str, specific: tuple[list, list], s: dict, rng: random.Random) -> str:
    if group in (0, 1):
        m = rng.choice(specific[group])
    elif group in (2, 3):
        m = rng.choice(GENERIC[group - 2])
    else:
        m = f"{LABEL_WORDS[label]}: " + rng.choice(specific[0] + specific[1])
        m = m[: m.index(":") + 2] + m[m.index(":") + 2].lower() + m[m.index(":") + 3:]
    m = fill(m.replace("{", "@").replace("}", "@"), s)
    return m


def _snippet_diff(rng, n: Names, lang: str, before: str, after: str, s: dict, probe=False) -> str:
    gen = Gen(lang, n, rng)
    mod = make_module(gen, rng.choice([0, 1, 1, 2]))
    head = "\n".join(mod.head) + "\n"
    funcs = [("\n".join(gen.render_func(f)) + "\n") for f in mod.funcs]
    pos = rng.randrange(len(funcs) + 1)
    sep = "\n\n" if lang == "py" else "\n"

    def build(snip):
        parts = funcs[:pos] + [fill(snip, s)] + funcs[pos:]
        return head + sep.join(p.rstrip("\n") + "\n" for p in parts)
    return file_diff(src_path(lang, n, probe, gen), build(before), build(after), rng, context=rng.choice([3, 3, 4]))


# ---------------------------------------------------------------------------- per-label makers
def mk_snippet(label):
    def f(rng, n, s, lang, sub):
        lang_, before, after, g0, g1 = SNIPPETS[label][sub]
        return _snippet_diff(rng, n, lang_, before, after, s), (g0, g1)
    return f


def mk_refactor_gen(rng, n, s, lang, sub):
    """sub 'rename_local' or 'extract_const' on a generated module (behaviour identical)."""
    gen = Gen(lang, n, rng)
    mod = make_module(gen, rng.choice([1, 2, 3]))
    after = mod.copy()
    if sub == "rename_local":
        f = after.funcs[-1]
        if not rename_local(gen, f):
            return None
        g = (["Rename local variable in @fn@", "Clearer variable name in @fn@"], ["Tidy naming in @mod@", "Readability pass on @fn@"])
        s = dict(s, fn=f.name)
        return module_diff(src_path(lang, n, False, gen), mod, after, rng), g, s
    # extract_const: replace a numeric literal in one statement with a named module constant
    for f in after.funcs:
        for i, st in enumerate(f.body):
            import re as _re
            m = _re.search(r"\b(\d{2,})\b", st)
            if m:
                name = case(["max", n.noun()], "upper") if lang in ("py", "go", "js") else "MAX"
                if lang == "go":
                    name = case(["max", n.noun()], "camel")
                lit = m.group(1)
                f.body[i] = _re.sub(rf"\b{lit}\b", name, st)
                decl = {"py": f"{name} = {lit}", "js": f"const {name} = {lit};", "ts": f"const {name} = {lit};",
                        "go": f"const {name} = {lit}"}[lang]
                after.head = list(after.head) + [decl, ""]
                g = (["Extract @mod@ limit into a constant", "Name the magic number in @fn@"],
                     ["Replace literal with a named constant", "Tidy up @fn@ constants"])
                s = dict(s, fn=f.name)
                return module_diff(src_path(lang, n, False, gen), mod, after, rng), g, s
    return None


def mk_docs(rng, n, s, lang, sub):
    if sub == "comment":
        gen = Gen(lang, n, rng)
        mod = make_module(gen, rng.choice([1, 2, 3]))
        after = mod.copy()
        edited = rng.sample(after.funcs, rng.randint(1, len(after.funcs)))
        for f in edited:
            edit_comment(gen, f)
        s["fn"] = edited[0].name
        g = (["Explain @fn@ arguments", "Clarify comments in @mod@"], ["Describe what @fn@ returns", "Reword @x@ comments"])
        return module_diff(src_path(lang, n, False, gen), mod, after, rng), g
    parts = []
    for _ in range(rng.randint(1, 2)):
        p = path_of("docs", rng, n, False)
        b, a = content_pair(p, rng, n)
        parts.append(file_diff(p, b, a, rng, new=rng.random() < 0.15))
    g = (["Clarify how @x@ retries work", "Explain the @x@ setup steps"], ["Note the @K@_URL variable", "Describe @x@ options in more detail"])
    return "\n".join(parts), g


TEST_SRC = {
    "py": ("def test_@fn@_@k@():\n    assert @fn@(@n@) == @n@\n",
           "def test_@fn@_@k@():\n    assert @fn@(@n@) == @n@\n\n\ndef test_@fn@_empty():\n    assert @fn@(0) == 0\n\n\ndef test_@fn@_rejects_negative():\n    with pytest.raises(ValueError):\n        @fn@(-1)\n"),
    "js": ("describe('@fnc@', () => {\n  it('handles @k@', () => {\n    expect(@fnc@(@n@)).toBe(@n@);\n  });\n});\n",
           "describe('@fnc@', () => {\n  it('handles @k@', () => {\n    expect(@fnc@(@n@)).toBe(@n@);\n  });\n\n  it('returns 0 for empty input', () => {\n    expect(@fnc@(0)).toBe(0);\n  });\n\n  it('throws on negative input', () => {\n    expect(() => @fnc@(-1)).toThrow();\n  });\n});\n"),
    "go": ("func Test@FN@(t *testing.T) {\n\tif got := @FN@(@n@); got != @n@ {\n\t\tt.Fatalf(\"got %d\", got)\n\t}\n}\n",
           "func Test@FN@(t *testing.T) {\n\tcases := []struct{ in, want int }{{@n@, @n@}, {0, 0}, {1, 1}}\n\tfor _, c := range cases {\n\t\tif got := @FN@(c.in); got != c.want {\n\t\t\tt.Fatalf(\"%d: got %d\", c.in, got)\n\t\t}\n\t}\n}\n"),
}


def mk_test(rng, n, s, lang, sub):
    s["fn"] = {"py": s["fn"], "js": s["fnc"], "go": s["FN"]}[lang]  # the message names the tested function
    parts = []
    for _ in range(rng.randint(1, 2)):
        if lang == "py":
            p = f"tests/{rng.choice(['', 'unit/'])}test_{n.noun()}.py"
            hd = f"import pytest\n\nfrom {n.project()}.{s['mod']} import @fn@\n\n\n"
        elif lang == "js":
            p = f"src/{n.noun()}/{n.noun()}.test.{rng.choice(['js', 'ts'])}"
            hd = f"import {{ @fnc@ }} from './{s['mod']}';\n\n"
        else:
            p = f"internal/{n.noun()}/{n.noun()}_test.go"
            hd = f"package {s['mod']}\n\nimport \"testing\"\n\n"
        b, a = TEST_SRC[lang]
        new = rng.random() < 0.3
        parts.append(file_diff(p, fill(hd + b, s), fill(hd + a, s), rng, new=new))
    g = (["Cover @fn@ with empty input", "Check @fn@ rejects negative values"], ["More assertions for @fn@", "Exercise @x@ edge cases"])
    return "\n".join(parts), g


def mk_build(rng, n, s, lang, sub):
    if sub == "manifest":
        from . import fam_deps
        fmt = rng.choice(["requirements", "packagejson", "cargo", "gomod"])
        r = None
        for _ in range(20):
            r = fam_deps.make_deps(rng, n, fmt, rng.choice(["add_dep", "rm_dep"]) if fmt == "gomod" else rng.choice(["major_bump", "add_dep", "rm_dep"]),
                                   rng.choice(["yes", "no"]), 0.4, False)
            if r is not None:
                break
        if r is None:
            return None
        g = (["Update dependency versions", "Adjust dependencies"], ["Dependency updates", "Refresh third-party packages"])
        return r[1], g
    if sub == "docker":
        p = "Dockerfile"
    elif sub == "ci":
        p = path_of("ci", rng, n, False)
    elif sub == "make":
        p = "Makefile"
    else:  # lockfile
        pkg = n.noun()
        v1, v2 = s["ver"], f"{int(s['ver'].split('.')[0])}.{int(s['ver'].split('.')[1]) + 1}.0"
        integ = lambda: "sha512-" + "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") for _ in range(40))
        b = (f'{{\n  "name": "{n.project()}",\n  "lockfileVersion": 3,\n  "packages": {{\n    "node_modules/{pkg}": {{\n'
             f'      "version": "{v1}",\n      "resolved": "https://registry.npmjs.org/{pkg}/-/{pkg}-{v1}.tgz",\n'
             f'      "integrity": "{integ()}"\n    }}\n  }}\n}}\n')
        a = b.replace(v1, v2)
        a = a.replace(a.split('"integrity": "')[1].split('"')[0], integ())
        g = (["Regenerate package-lock.json", "Refresh lockfile"], ["Lock @pkg@ to the latest patch", "Sync lockfile with package.json"])
        return file_diff("package-lock.json", b, a, rng), g
    b, a = content_pair(p, rng, n)
    g = {"docker": (["Use Python 3.12 base image", "Move image to newer base"], ["Newer runtime in the container", "Update base image"]),
         "ci": (["Run the pipeline on newer runners", "Update toolchain version in pipeline"], ["Pipeline uses a newer image", "Bump runner image"]),
         "make": (["Stop the suite on first error in make", "Tweak make targets"], ["Make target flags", "Adjust Makefile"])}[sub]
    return file_diff(p, b, a, rng), g


def mk_chore(rng, n, s, lang, sub):
    if sub == "gitignore":
        b = "__pycache__/\n*.pyc\n.venv/\n"
        a = b + rng.choice([".idea/\n.vscode/\n", ".DS_Store\n", "*.log\ncoverage/\n", f"{n.noun()}.local.json\n"])
        g = (["Ignore editor files", "Ignore local artifacts"], ["Keep local files out of git", "Update ignore list"])
        return file_diff(".gitignore", b, a, rng), g
    if sub == "editorconfig":
        b = "root = true\n\n[*]\nindent_style = space\nindent_size = 4\n"
        a = b + "end_of_line = lf\ninsert_final_newline = true\n"
        g = (["Normalise line endings in editors", "Editor settings for the repo"], ["Add final newline rule", "Update editorconfig"])
        return file_diff(".editorconfig", b, a, rng), g
    if sub == "version":
        maj, mi, pa = (int(x) for x in s["ver"].split("."))
        new = f"{maj}.{mi}.{pa + 1}"
        if rng.random() < 0.5:
            p, b, a = f"src/{n.project()}/__init__.py", f'__version__ = "{s["ver"]}"\n', f'__version__ = "{new}"\n'
        else:
            p, b, a = "VERSION", s["ver"] + "\n", new + "\n"
        g = (["Bump version to " + new, "Release " + new], ["Prepare " + new, "Version " + new])
        return file_diff(p, b, a, rng), g
    if sub == "codeowners":
        b, a = content_pair(".github/CODEOWNERS", rng, n)
        g = (["Update @x@ owners", "New owners for src"], ["Reassign review ownership", "Owners file update"])
        return file_diff(".github/CODEOWNERS", b, a, rng), g
    if sub == "license_year":
        y = rng.randint(2019, 2024)
        b = f"MIT License\n\nCopyright (c) {y} {n.org().title()} Inc.\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
        a = b.replace(str(y), f"{y}-2025")
        g = (["Update copyright year", "Extend copyright range"], ["New year in LICENSE", "LICENSE year"])
        return file_diff("LICENSE", b, a, rng), g
    # stray files
    p = rng.choice([".DS_Store", f"{n.noun()}.orig", f"scratch/{n.noun()}.txt"])
    g = (["Remove stray files", "Delete leftover @x@ file"], ["Clean up repo root", "Drop accidental commit of a temp file"])
    return file_diff(p, "Bud1 binary placeholder\n" if p == ".DS_Store" else f"{n.noun()} {n.noun()}\n", "", rng, deleted=True), g


def subkinds() -> dict[str, list[tuple[str, str]]]:
    """label -> list of (lang, subkind id)."""
    out = {lab: [] for lab in LABELS}
    for lab in ("perf", "security", "bugfix", "feature", "refactor"):
        for i, sn in enumerate(SNIPPETS[lab]):
            out[lab].append((sn[0], f"snip{i}"))
    for lang in ("py", "js", "go"):
        out["refactor"] += [(lang, "rename_local"), (lang, "extract_const")]
        out["docs"].append((lang, "comment"))
        out["test"].append((lang, "tests"))
    out["docs"] += [("any", "files"), ("any", "files2")]
    out["build"] += [("any", "manifest"), ("any", "docker"), ("any", "ci"), ("any", "make"), ("any", "lockfile")]
    out["chore"] += [("any", x) for x in ("gitignore", "editorconfig", "version", "codeowners", "license_year", "stray")]
    return out


def make_ct(rng: random.Random, n: Names, label: str, lang: str, sub: str, msg_group: int):
    s = _slots(rng, n)
    if sub.startswith("snip"):
        r = mk_snippet(label)(rng, n, s, lang, int(sub[4:]))
    elif label == "refactor":
        r = mk_refactor_gen(rng, n, s, lang, sub)
        if r is None:
            return None
        diff, g, s = r
        r = (diff, g)
    elif label == "docs":
        r = mk_docs(rng, n, s, lang if lang != "any" else "py", "comment" if sub == "comment" else "files")
    elif label == "test":
        r = mk_test(rng, n, s, lang, sub)
    elif label == "build":
        r = mk_build(rng, n, s, lang, sub)
    elif label == "chore":
        r = mk_chore(rng, n, s, lang, sub)
    else:
        raise ValueError((label, sub))
    if r is None:
        return None
    diff, groups = r
    groups = (list(groups[0]), list(groups[1]))
    msg = _msgs(msg_group, label, groups, s, rng)
    body = ""
    if rng.random() < 0.2:
        body = "\n\n" + rng.choice([f"Refs {s['ticket']}.", f"Reported by the {s['x']} team.", "See discussion in the PR."])
    return f"{msg}{body}\n\n{diff}"
