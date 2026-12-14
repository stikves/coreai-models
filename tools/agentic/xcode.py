#!/usr/bin/env python3
# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause
"""tools/agentic/xcode.py --model NAME [options]: see README.md. Runs itself through uv."""

import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
command = ["uv", "run", "--quiet", "--project", str(here), "coreai-agentic", "xcode"]
try:
    os.execvp("uv", [*command, *sys.argv[1:]])
except FileNotFoundError:
    sys.exit("uv is not installed: run tools/agentic/setup.sh")
