#!/usr/bin/env python3
"""Compatibility facade re-exporting modular training/stage_a/ data modules.

Zero-cycle DAG:
  data_types -> geometry, leakage -> normalizers -> encoding, wds_and_zip -> prefetch
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage_a.data_types import *  # noqa: F401,F403,E402
from stage_a.data_types import _clamp, _clamp_bbox_norm1000, _is_blocked_source_tag, _make_sample  # noqa: F401,E402
from stage_a.geometry import *  # noqa: F401,F403,E402
from stage_a.leakage import *  # noqa: F401,F403,E402
from stage_a.leakage import _canonical_rgb_sha256_bytes  # noqa: F401,E402
from stage_a.normalizers import *  # noqa: F401,F403,E402
from stage_a.normalizers import _bbox_crop_rgb_std  # noqa: F401,E402
from stage_a.encoding import *  # noqa: F401,F403,E402
from stage_a.wds_and_zip import *  # noqa: F401,F403,E402
from stage_a.wds_and_zip import _CrossHostStripAuthRedirect, _hf_download_with_retry  # noqa: F401,E402
from stage_a.prefetch import *  # noqa: F401,F403,E402
from stage_a.prefetch import _find_hard_negative_crop_transform, _spatial_cluster_queries  # noqa: F401,E402
