# Superseded lookup runs

These four lookup-probe runs used `probe.py` before the 2026-11-18 fix: the numeric-free padding
could reuse the asked key with a text value (16/150 items at 512 tokens, 44 at 1k, 78 at 2k), so
under YAML last-wins some items had no correct option. They are kept as evidence only;
`report.py` reads `results/*.json` and does not see this folder. The replacement runs are
`../lookup2-*.json` (same seeds, same questions, asked key and decoy keys unique).
