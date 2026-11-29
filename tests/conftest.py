# SPDX-License-Identifier: CC0-1.0
"""Tests never use the network: a released model that is not installed raises instead of
downloading (OJAS_OFFLINE=1). Download tests serve local files and unset it themselves."""

import os

os.environ.setdefault("OJAS_OFFLINE", "1")
