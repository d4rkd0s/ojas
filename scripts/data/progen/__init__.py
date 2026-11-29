# SPDX-License-Identifier: CC0-1.0
"""Program-labelled data for Ojas v1.1 and v1.2 (docs/DATASET_V1_1.md, docs/DATASET_V1_2.md).

Every item here is written by code and labelled by code: a generator builds a structured change
(functions, test outcomes, files, SQL operations, manifests, configs, stack frames), renders it as
realistic text, and computes the answer from the structure. No model writes or labels anything.
All output is CC0-1.0.
"""

VERSION = "1.2.0"
V11_VERSION = "1.1.0"  # the v1.1 build (build.py) keeps stamping its rows with the version that made them
