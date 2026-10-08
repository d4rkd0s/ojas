# Ojas: name and license research (2026-10-08)

## 1. Name check

**Spelling.** ओजस् is IAST **ojas** (Sanskrit *o* is always long, so it takes no macron). It is a neuter noun meaning "bodily strength, vigour, energy, vitality". In Ayurveda it is the refined vital essence that sustains immunity and vitality [1][2]. The nominative singular is ओजः *ojaḥ*. **"Ojus" is a phonetic spelling**: in Hindi the short *a* is said as a schwa ("OH-jus"). Standard romanization everywhere is **Ojas**. Use that.

**Collisions (checked live today):**

| Registry | `ojas` | Notes |
|---|---|---|
| PyPI | **free** (JSON API and `/simple/ojas/` both return 404) | `ojas-ai`, `ojasml`, `ojas-lm`, `ojaslm` are also free |
| npm | taken | a trivial "utility" package, v1.0.0, ISC, last touched 2024-12 |
| crates.io | free | |
| GitHub user/org | `ojas` taken (a personal account); `ojas-ai` taken (user) | `ojasml`, `ojas-lm`, `ojaslm`, `ojas-project` free |
| GitHub repos | ~2,190 hits, none notable (top hit 17 stars). The closest is `namdpran8/Ojas`, an Android heart-rate app (5 stars) | |
| Hugging Face | `ojas` username taken (HF users and orgs share one namespace). There are many personal `ojas…` repos but no "Ojas" model family | `ojas-ai`, `ojasml`, `ojas-lm` free |
| USPTO (via Justia mirror, 58 results) | **No OJAS mark in software classes 9/42.** The marks cover supplements, cosmetics, incense, foods, speakers, yoga goods, podcasts and spa services | not checked for live/dead status; this was a quick search, not legal clearance |
| Companies | Ojas Softech (India, AstroSage, "AI astrology"), Ojas AI Tech (Pune, WhatsApp automation), Ojas Technologies (Kathmandu, AI automation agency), Ojas Innovations | all are service firms, none ships an open model under the name |

**Verdict:** `pip install ojas` is available. Claim it soon with a placeholder release. "Ojas" is crowded in wellness, but no one is using it for open models. Suggested namespaces: PyPI `ojas`, GitHub org `ojasml` or `ojas-lm`, HF org `ojas-lm` (since `ojas` is taken). If the bare PyPI name is lost, fall back to `ojas-lm` (clearest) and then `ojasml`. Avoid `ojas-ai`, because that GitHub handle belongs to someone else.

## 2. License comparison

| License | SPDX | OSI-approved | Patent grant | Attribution required | GitHub picker | HF `license:` tag |
|---|---|---|---|---|---|---|
| CC0 1.0 | `CC0-1.0` | **No** (submitted 2012, not approved; OSI "does not recommend" it for software) [3] | **Expressly withheld** (§4a) | No | Yes | `cc0-1.0` |
| Unlicense | `Unlicense` | Yes [4] | Silent | No | Yes | `unlicense` |
| 0BSD | `0BSD` | Yes [4] | Silent | No | Detected by the API, **not in the picker** | **None** (use `other` + `license_name`) |
| MIT-0 | `MIT-0` | Yes [4] | Silent | No | Detected, not in the picker | **None** (use `other`) |
| MIT | `MIT` | Yes | Silent | Yes (keep the notice) | Yes | `mit` |
| Apache-2.0 | `Apache-2.0` | Yes | **Express grant** plus patent-retaliation clause | Yes (license copy, NOTICE, change markings) | Yes | `apache-2.0` |

GitHub's picker lists 13 licenses [5]. 0BSD and MIT-0 are recognized by the licensee detector but you have to paste them in yourself. The HF tag list includes `cc0-1.0`, `unlicense` and `pddl`, but has no 0BSD or MIT-0 [6].

**CC0 §4(a)** reads: *"No trademark or patent rights held by Affirmer are waived, abandoned, surrendered, licensed or otherwise affected by this document."* [7] For code this is a real hole. A licensor who holds a patent keeps it, and some argue CC0's explicit carve-out is worse than silence, because silence can support an implied license. That is why:
- **Fedora (2022)** reclassified CC0 as "allowed-content only", so it is no longer accepted for code, citing patent uncertainty [8][9].
- **Google** bars its engineers from patching projects under "public domain dedications (including CC0 and Unlicense)". It **makes an exception for 0BSD** [10]. Internally, Google classes 0BSD, CC0 and Unlicense alike as "unencumbered" third-party code [11].
- **OSI** never approved CC0 [3].

**The "PD fails in some jurisdictions" problem.** Many civil-law countries (e.g. Germany) don't let authors waive copyright or moral rights. CC0 handles this well. It has a three-layer design: waiver, then **§3 Public License Fallback** (an unconditional, royalty-free, irrevocable license wherever the waiver is ineffective), then a non-assertion promise [7]. The Unlicense attempts the same thing with a short, legally thin text, and it does not name a fallback license, which is why many lawyers dislike it [12]. 0BSD and MIT-0 avoid the problem altogether: they are ordinary copyright licenses with the attribution condition removed, so they hold up everywhere.

**What 2025–26 releases actually use** (HF API, live):
- Datasets: FineWeb, FineWeb-Edu, Dolma, OLMo-mix, SmolLM-corpus are all **ODC-By**; TinyStories is **CDLA-Sharing-1.0**.
- Models: OLMo 2/3, SmolLM2/3, Qwen3-0.6B, Pythia, gpt-oss, Comma v0.1 are all **Apache-2.0**; karpathy's nanochat is **MIT**.
- CC0 shows up mainly for curated public-domain *data* (e.g. Wikidata, many scientific datasets). Major model weights rarely use it. CC0 for weights or data is still legitimate and maximally open: CC licenses are built for non-code works, and Fedora still accepts CC0 for content. Patent risk is marginal for a data file, much less so for code. The copyrightability of weights is unsettled, and CC0 covers that case too, since it waives whatever rights exist, including database rights (§2).

## 3. Recommendation

**Split the licenses.** A single CC0 would work for data and weights, but it is the weakest option for code: it is not OSI-approved, Fedora won't package it, and Google can't contribute.

- **Code → 0BSD.** It is OSI-approved, needs no attribution, is the license Google explicitly exempts, and works in every jurisdiction. MIT-0 is equivalent; 0BSD is the better-known name. Choose **Apache-2.0** if you want an express patent grant more than you want "no strings". That is the only real trade-off.
- **Training data you create + model weights → CC0-1.0.** HF tag `cc0-1.0`.
- **Third-party data:** keep its upstream license (e.g. ODC-By for FineWeb). **You cannot relicense it as CC0.** List each source in the dataset card.

**Layout:**
```
LICENSE              # 0BSD full text (code); first line points to the others
LICENSES/0BSD.txt
LICENSES/CC0-1.0.txt # full CC0 legal code (not just the deed)
NOTICE               # only if any Apache-2.0 upstream is used
REUSE.toml or SPDX headers: `SPDX-License-Identifier: 0BSD` in each .py
```
On the HF model and dataset repos, set `license: cc0-1.0` in the card YAML. On a 0BSD code mirror, set `license: other`, `license_name: 0bsd`.

**README section (draft):**
> ## License
> Ojas is released to be used for anything, by anyone, with no conditions.
> - **Source code** is licensed under [0BSD](LICENSES/0BSD.txt) (`SPDX: 0BSD`). No attribution required.
> - **Model weights and the original Ojas training data** are dedicated to the public domain under [CC0 1.0](LICENSES/CC0-1.0.txt). Where that dedication isn't legally possible, CC0's fallback license grants the same freedoms.
> - Third-party datasets keep their own licenses; see `DATA_SOURCES.md`.
> Credit is appreciated but never required.

**Apache-2.0 base weights.** If Ojas fine-tunes an Apache-2.0 model (e.g. SmolLM, OLMo, Qwen3-0.6B), the fine-tuned weights are probably a Derivative Work. Apache §4 lets you license "Your modifications, or … such Derivative Works as a whole" under different terms, but only if your distribution "otherwise complies with" the license [13]. So you can label your release CC0, but anyone who redistributes the weights still owes the upstream obligations: include the Apache-2.0 text, keep the upstream NOTICE, and state that the files were modified. In practice the release is **not truly "no strings"**. Ship `LICENSES/Apache-2.0.txt` and the upstream NOTICE, and in the README say: "Weights derived from X (Apache-2.0); our changes are CC0." Weights copyrightability is unsettled, but don't rely on it. **For a clean CC0 release, train from scratch** (feasible at hobby scale, nanochat-style) or start from a base model that is itself CC0, public domain or 0BSD.

## 4. Card obligations and AI-specific norms

**Minimum model card (HF README YAML + prose):** `license`, `language`, `pipeline_tag: text-generation`, `datasets:`, `base_model:` (if any). The prose should cover intended use, limitations and bias, training data summary, training procedure and compute (GPU-hours, est. FLOPs), eval results, and a "not for high-stakes use" note.

**Minimum dataset card:** source list with per-source license, collection and filtering method, PII handling, known gaps, and an opt-out/contact line.

**EU AI Act.** GPAI obligations apply from 2 Aug 2025.
- Under the Commission's guidelines, a model is GPAI only if it was trained with **more than 10²³ FLOPs** and has general language capability [14]. A hobby-scale model (well under ~1B params on modest data) almost certainly falls below that line, so the GPAI duties don't apply at all.
- Even above the line, **Art. 53(2)** exempts free and open-source models with public weights from the Annex XI/XII documentation duties (points a–b), unless the model carries systemic risk [15]. Two duties survive the exemption: a copyright policy (TDM opt-out respect) and a public training-data summary (53(1)(c)–(d)).
- **Art. 2(12)** separately excludes FOSS AI *systems* unless they are high-risk, prohibited, or fall under the Art. 50 transparency rules [16].
- Practical norm: publish the data-source list and estimated FLOPs anyway. It costs nothing and covers you if scale grows.

## Sources
1. learnsanskrit.cc (Monier-Williams), https://www.learnsanskrit.cc/translate?search=ojas&dir=se
2. WisdomLib, "Ojas", https://www.wisdomlib.org/definition/ojas
3. OSI FAQ, CC0 entry, https://opensource.org/faq
4. OSI license pages: https://opensource.org/license/0bsd, https://opensource.org/license/mit-0, https://opensource.org/license/unlicense
5. GitHub licenses API (`gh api licenses`), https://docs.github.com/en/rest/licenses
6. Hugging Face Hub licenses, https://huggingface.co/docs/hub/repositories-licenses
7. CC0 1.0 legal code, https://creativecommons.org/publicdomain/zero/1.0/legalcode.en
8. Fedora legal list, "Change in classification of CC0", https://lists.fedoraproject.org/archives/list/legal@lists.fedoraproject.org/thread/RRYM3CLYJYW64VSQIXY6IF3TCDZGS6LM/
9. The Register, 2022-07-26, https://www.theregister.com/software/2022/07/26/fedora-sours-on-cc-no-rights-reserved-license/1370176
10. Google OSPO, patching policy, https://opensource.google/documentation/reference/patching
11. Google OSPO, third-party license categories, https://opensource.google/documentation/reference/thirdparty/licenses
12. "Don't use the Unlicense", https://chrismorgan.info/blog/unlicense/
13. Apache License 2.0 §4, https://www.apache.org/licenses/LICENSE-2.0.txt
14. European Commission, GPAI provider guidelines, https://digital-strategy.ec.europa.eu/en/policies/guidelines-gpai-providers
15. AI Act Art. 53, https://artificialintelligenceact.eu/article/53/
16. AI Act Art. 2, https://artificialintelligenceact.eu/article/2/
17. Registry checks (live): https://pypi.org/pypi/ojas/json, https://registry.npmjs.org/ojas, https://crates.io/api/v1/crates/ojas, https://huggingface.co/api/models?search=ojas, https://trademarks.justia.com/search?q=ojas
