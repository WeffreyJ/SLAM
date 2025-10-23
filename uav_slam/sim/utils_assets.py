from __future__ import annotations

import inspect
from pathlib import Path
from typing import Optional


def resolve_humanoid_asset() -> Optional[Path]:
    """Return a usable MuJoCo humanoid asset, preferring local copies.

    If a project-local asset exists at data/assets/humanoid.xml it is used.
    Otherwise the function attempts to reuse Gymnasium's bundled humanoid,
    crediting their distribution by returning that path. When neither path
    exists, the function returns None so callers may fall back to internal XMLs.
    """

    local_asset = Path("data/assets/humanoid.xml")
    if local_asset.exists():
        return local_asset

    try:
        import gymnasium.envs.mujoco as gym_mj
    except ImportError:
        return None

    assets_dir = Path(inspect.getfile(gym_mj)).parent / "assets"
    candidate = assets_dir / "humanoid.xml"
    return candidate if candidate.exists() else None
