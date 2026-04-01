from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MAP_DIR = PROJECT_DIR / "CCRLMaps"
DEFAULT_MANIFEST_PATH = PROJECT_DIR / "map_manifest.json"


@dataclass(frozen=True)
class MapMetadata:
    filename: str
    path: Path
    split: str
    fixed_spawn_row: int
    fixed_spawn_col: int


def _manifest_root(manifest_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST_PATH
    if not path.exists():
        return {"maps": {}, "defaults": {}}
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid map manifest at {path}")
    payload.setdefault("defaults", {})
    payload.setdefault("maps", {})
    return payload


def load_map_manifest(manifest_path: str | Path | None = None) -> dict[str, Any]:
    return _manifest_root(manifest_path)


def _map_sort_key(path: Path):
    numbers = tuple(int(item) for item in re.findall(r"\d+", path.stem))
    if numbers:
        return (0, *numbers, path.stem.lower())
    return (1, path.stem.lower())


def discover_ccrl_maps(map_dir: str | Path | None = None) -> list[Path]:
    root = Path(map_dir) if map_dir is not None else DEFAULT_MAP_DIR
    root = root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Map directory does not exist: {root}")
    maps = sorted(
        [path for path in root.glob("*.npy") if path.is_file()],
        key=_map_sort_key,
    )
    if not maps:
        raise FileNotFoundError(f"No .npy maps found under {root}")
    return maps


def infer_map_split(filename: str) -> str:
    lowered = filename.lower()
    if lowered.startswith("train_map_"):
        return "train"
    if lowered.startswith("test_map_"):
        return "test"
    return "train"


def resolve_map_metadata(
    map_file: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> MapMetadata:
    manifest = _manifest_root(manifest_path)
    map_path = Path(map_file).resolve()
    filename = map_path.name
    entry = manifest.get("maps", {}).get(filename, {})
    defaults = manifest.get("defaults", {})

    split = str(entry.get("split") or defaults.get("split") or infer_map_split(filename))
    fixed_spawn = entry.get("fixed_spawn") or defaults.get("fixed_spawn") or [0, 0]
    if not isinstance(fixed_spawn, Sequence) or len(fixed_spawn) != 2:
        raise ValueError(f"Invalid fixed_spawn for {filename}: {fixed_spawn}")

    return MapMetadata(
        filename=filename,
        path=map_path,
        split=split,
        fixed_spawn_row=int(fixed_spawn[0]),
        fixed_spawn_col=int(fixed_spawn[1]),
    )


def resolve_split_map_files(
    *,
    split: str,
    map_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> list[str]:
    result: list[str] = []
    for map_path in discover_ccrl_maps(map_dir):
        metadata = resolve_map_metadata(map_path, manifest_path=manifest_path)
        if metadata.split == split:
            result.append(str(metadata.path))
    return result


def repeat_map_files_for_envs(
    map_files: Sequence[str | Path],
    total_envs: int,
) -> list[str]:
    normalized = [str(Path(map_file).resolve()) for map_file in map_files]
    if not normalized:
        raise ValueError("repeat_map_files_for_envs requires at least one map")
    if total_envs <= 0:
        raise ValueError(f"total_envs must be positive, got {total_envs}")
    return [normalized[index % len(normalized)] for index in range(total_envs)]


def expand_weighted_map_plan(weighted_plan: Iterable[tuple[str | Path, int]]) -> list[str]:
    expanded: list[str] = []
    for map_file, count in weighted_plan:
        count_int = int(count)
        if count_int <= 0:
            continue
        expanded.extend([str(Path(map_file).resolve())] * count_int)
    if not expanded:
        raise ValueError("Expanded map plan is empty")
    return expanded
