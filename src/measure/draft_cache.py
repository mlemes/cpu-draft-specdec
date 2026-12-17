"""Check the operator-provisioned CAT partition and sample A0-validated counters."""
import re
from pathlib import Path

from measure.resctrl import Resctrl

GROUP_NAME = "draftbench"
WAYS = (1, 2, 4, 8, 14)


def _l3_mask(path: Path) -> int:
    lines = [line.strip() for line in path.read_text().splitlines() if line.lstrip().startswith("L3:")]
    match = re.fullmatch(r"L3:\s*0\s*=\s*([0-9A-Fa-f]+)", lines[0]) if len(lines) == 1 else None
    if not match:
        raise ValueError(f"{path}: expected a single L3 domain 0")
    return int(match[1], 16)


def check_group(rc: Resctrl, ways: int) -> None:
    """Validate before changing masks or launching a worker."""
    if type(ways) is not int or ways not in WAYS:
        raise ValueError(f"unsupported CAT allocation {ways!r}")
    info = rc.info()
    if info["cbm_mask"] != 0xffff or not {"mbm_total_bytes", "llc_occupancy"}.issubset(info["mon_features"]):
        raise ValueError("expected 16 ways with MBM and occupancy")
    if _l3_mask(rc.root / "schemata") not in (0x4000, 0x8000, 0xc000):
        raise ValueError("background work must be confined to the top two ways")
    group = rc.root / GROUP_NAME
    if _l3_mask(group / "schemata") != (1 << ways) - 1:
        raise ValueError(f"expected low {ways} ways in {GROUP_NAME}")
    if (group / "tasks").read_text().strip():
        raise ValueError(f"{GROUP_NAME} already in use")


def sample(rc: Resctrl) -> tuple[int, int]:
    readings = rc.read_mbm_total(GROUP_NAME), rc.read_occupancy(GROUP_NAME)
    if min(readings) < 0:
        raise ValueError("negative resctrl reading")
    return readings


def traffic_per_token(start: int, end: int, tokens: int) -> float:
    if not 0 <= start <= end or tokens <= 0:
        raise ValueError("invalid traffic delta or token count")
    return (end - start) / tokens
