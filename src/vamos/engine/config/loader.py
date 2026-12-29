"""
Config loading utilities shared by CLI and programmatic entrypoints.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

_YAML_SUFFIXES = (".yaml", ".yml")
_YAML_MERGE_TAG = "tag:yaml.org,2002:merge"


def load_experiment_spec(path: str) -> dict[str, Any]:
    """
    Load a YAML or JSON experiment specification.

    :func:`read_config_file` says which files it rejects.
    """
    spec_path = Path(path).expanduser().resolve()
    if not spec_path.exists():
        raise FileNotFoundError(f"Config file '{spec_path}' does not exist.")
    data = read_config_file(spec_path)
    return cast(dict[str, Any], data or {} if spec_path.suffix.lower() in _YAML_SUFFIXES else data)


def read_config_file(spec_path: Path) -> Any:
    """
    The plain data of a YAML or JSON file, by its suffix.

    A key repeated in the same mapping raises ``ValueError``: YAML and JSON
    parsers otherwise keep the last value without warning. The YAML merge key
    ``<<`` counts as any other (development after 1.6.0): PyYAML 6.0.5 keeps the
    last one, and earlier versions merged them all. The mapping's own keys may
    still override those of ``<<: *anchor`` or ``<<: [*one, *other]``.
    """
    if spec_path.suffix.lower() in _YAML_SUFFIXES:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("YAML config requested but PyYAML is not installed. Install with 'pip install pyyaml'.") from exc
        with spec_path.open("r", encoding="utf-8") as fh:
            # The loader is a yaml.SafeLoader subclass: it builds plain data only.
            return yaml.load(fh, Loader=_unique_key_yaml_loader(yaml, spec_path))
    with spec_path.open("r", encoding="utf-8") as fh:
        return json.load(fh, object_pairs_hook=lambda pairs: _unique_json_object(pairs, spec_path))


def _unique_json_object(pairs: Iterable[tuple[str, Any]], spec_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate key {key!r} in config file '{spec_path}'.")
        out[key] = value
    return out


def _unique_key_yaml_loader(yaml: ModuleType, spec_path: Path) -> type:
    """A ``yaml.SafeLoader`` subclass that rejects a key repeated in one mapping."""

    def construct_mapping(loader: Any, node: Any) -> dict[Any, Any]:
        seen: set[Any] = set()
        merged = False
        for key_node, _value_node in node.value:
            if key_node.tag == _YAML_MERGE_TAG:
                if merged:
                    raise ValueError(
                        f"Duplicate key '<<' in config file '{spec_path}' (line {key_node.start_mark.line + 1}). "
                        "Merge several anchors with one key and a list: '<<: [*one, *other]'."
                    )
                merged = True
                continue
            key = loader.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
            except TypeError:  # unhashable key: the constructor reports it
                continue
            if duplicate:
                line = key_node.start_mark.line + 1
                raise ValueError(f"Duplicate key {key!r} in config file '{spec_path}' (line {line}).")
            seen.add(key)
        return cast(dict[Any, Any], loader.construct_mapping(node, deep=True))

    loader = type("_UniqueKeySafeLoader", (yaml.SafeLoader,), {})
    yaml.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping, Loader=loader)
    return loader
