"""Fast frontmatter auto-indexer with mtime-based cache invalidation and root precedence."""

import hashlib
import json
import os
import re
import stat
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from taxonomy.dag import CategoryDAG
from taxonomy.models import SkillMetadata
from taxonomy.schema import parse_skill_markdown

DEFAULT_SKILL_ROOTS = [
    Path("~/.gemini/config/skills").expanduser(),
    Path("~/.agents/skills").expanduser(),
    Path("~/.gemini/antigravity/builtin/skills").expanduser(),
]

DEFAULT_SKILLS_CONFIG_PATH = Path("~/.gemini/config/skills.json").expanduser()
DEFAULT_PLUGINS_DIR = Path("~/.gemini/config/plugins").expanduser()
DEFAULT_CONFIG_JSON_PATH = Path("~/.gemini/config/config.json").expanduser()
DEFAULT_POOL_DIR = Path("~/.gemini/taxonomy/pool").expanduser()
_INDEX_SNAPSHOT_VERSION = 2


def get_taxonomy_home() -> Path:
    """Resolve Taxonomy home directory, respecting TAXONOMY_HOME env override."""
    override = os.getenv("TAXONOMY_HOME")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    return Path("~/.gemini/taxonomy").expanduser()


def resolve_default_skill_roots(
    skills_config_path: Optional[Path | str] = None,
    plugins_dir: Optional[Path | str] = None,
    config_json_path: Optional[Path | str] = None,
    pool_dir: Optional[Path | str] = None,
) -> Tuple[List[Path], Set[str]]:
    """Resolve effective default skill roots + exclusions including config, plugins, and pool."""
    cfg_roots, cfg_excludes = load_skills_config(skills_config_path)
    plugin_pairs = load_plugin_skill_roots(plugins_dir, config_json_path)
    pool_pairs = load_pool_skill_roots(pool_dir)
    candidate_roots = [
        DEFAULT_SKILL_ROOTS[0],
        *cfg_roots,
        *DEFAULT_SKILL_ROOTS[1:-1],
        *(p for _, p in plugin_pairs),
        *(p for _, p in pool_pairs),
        DEFAULT_SKILL_ROOTS[-1],
    ]
    resolved_roots: List[Path] = []
    seen: Set[Path] = set()
    for p in candidate_roots:
        if p.exists():
            resolved = p.resolve()
            if resolved not in seen:
                resolved_roots.append(resolved)
                seen.add(resolved)
    return resolved_roots, cfg_excludes

_JSONC_STRING_OR_COMMENT_RE = re.compile(
    r'("(?:\\.|[^"\\])*")|//[^\r\n]*|/\*.*?\*/',
    re.DOTALL,
)
_JSONC_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _strip_jsonc(raw: str) -> str:
    """Strip // comments, /* */ comments, and trailing commas from JSONC safely."""
    no_comments = _JSONC_STRING_OR_COMMENT_RE.sub(
        lambda m: m.group(1) if m.group(1) is not None else "",
        raw,
    )
    return _JSONC_TRAILING_COMMA_RE.sub(r"\1", no_comments)


def load_plugin_skill_roots(
    plugins_dir: Optional[Path | str] = None,
    config_json_path: Optional[Path | str] = None,
) -> List[Tuple[str, Path]]:
    """Discover enabled Antigravity plugin skill roots under ~/.gemini/config/plugins/."""
    p_dir = Path(plugins_dir).expanduser() if plugins_dir is not None else DEFAULT_PLUGINS_DIR
    cfg_path = Path(config_json_path).expanduser() if config_json_path is not None else DEFAULT_CONFIG_JSON_PATH

    if not p_dir.is_dir():
        return []

    cfg_overrides: Dict[str, bool] = {}
    if cfg_path.is_file():
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            plugins_map = cfg_data.get("plugins", {}) if isinstance(cfg_data, dict) else {}
            if isinstance(plugins_map, dict):
                for k, v in plugins_map.items():
                    if isinstance(v, dict) and isinstance(v.get("enabled"), bool):
                        cfg_overrides[str(k)] = v["enabled"]
        except (OSError, json.JSONDecodeError):
            pass

    discovered: List[Tuple[str, Path]] = []
    for entry in sorted(p_dir.iterdir(), key=lambda e: e.name):
        if not entry.is_dir():
            continue

        manifest_path: Optional[Path] = None
        for rel in (
            entry / "plugin.json",
            entry / ".antigravity-plugin" / "plugin.json",
            entry / ".gemini-plugin" / "plugin.json",
        ):
            if rel.is_file():
                manifest_path = rel
                break
        if manifest_path is None:
            continue

        skills_sub = entry / "skills"
        if not skills_sub.is_dir():
            continue

        manifest_disabled = False
        try:
            manifest_data = json.loads(_strip_jsonc(manifest_path.read_text(encoding="utf-8")))
            if isinstance(manifest_data, dict) and isinstance(manifest_data.get("disabled"), bool):
                manifest_disabled = manifest_data["disabled"]
        except (OSError, json.JSONDecodeError):
            pass

        enabled = cfg_overrides[entry.name] if entry.name in cfg_overrides else (not manifest_disabled)
        if enabled:
            discovered.append((entry.name, skills_sub))

    return discovered


def load_pool_skill_roots(
    pool_dir: Optional[Path | str] = None,
) -> List[Tuple[str, Path]]:
    """Discover on-demand Taxonomy-pool skill roots under ~/.gemini/taxonomy/pool/."""
    if pool_dir is not None:
        p_dir = Path(pool_dir).expanduser()
    else:
        env_pool = os.getenv("TAXONOMY_POOL_DIR", "").strip()
        p_dir = Path(env_pool).expanduser() if env_pool else DEFAULT_POOL_DIR

    if not p_dir.is_dir():
        return []

    discovered: List[Tuple[str, Path]] = []
    saw_flat_skills = False
    for entry in sorted(p_dir.iterdir(), key=lambda e: e.name):
        if not entry.is_dir():
            continue

        skills_sub = entry / "skills"
        if skills_sub.is_dir():
            manifest_disabled = False
            for manifest_path in (entry / "pool.json", entry / "plugin.json"):
                if not manifest_path.is_file():
                    continue
                try:
                    manifest_data = json.loads(_strip_jsonc(manifest_path.read_text(encoding="utf-8")))
                    if isinstance(manifest_data, dict) and isinstance(manifest_data.get("disabled"), bool):
                        manifest_disabled = manifest_data["disabled"]
                except (OSError, json.JSONDecodeError):
                    pass
                break
            if not manifest_disabled:
                discovered.append((entry.name, skills_sub))
        elif (entry / "SKILL.md").is_file() and not saw_flat_skills:
            discovered.append(("pool", p_dir))
            saw_flat_skills = True

    return discovered


def load_skills_config(config_path: Optional[Path | str] = None) -> Tuple[List[Path], Set[str]]:
    """Read ~/.gemini/config/skills.json to discover configured skill roots and excluded skill names."""
    path = Path(config_path).expanduser() if config_path is not None else DEFAULT_SKILLS_CONFIG_PATH
    configured_roots: List[Path] = []
    excluded_skills: Set[str] = set()

    if not path.is_file():
        return configured_roots, excluded_skills

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data.get("entries", []) if isinstance(data, dict) else []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_path = entry.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                configured_roots.append(Path(raw_path).expanduser())
            excludes = entry.get("exclude", [])
            if isinstance(excludes, list):
                for item in excludes:
                    if isinstance(item, str) and item.strip():
                        excluded_skills.add(item.strip())
    except (OSError, json.JSONDecodeError):
        pass

    return configured_roots, excluded_skills


class SkillIndexer:
    """Discovers, parses, and indexes SKILL.md files directly from skill directories.

    Features:
    - File modification time (mtime) caching to avoid unnecessary disk I/O.
    - Root precedence: earlier roots in skills_roots override duplicate names in later roots.
    - Honors ~/.gemini/config/skills.json entries and exclusion lists.
    - Path-to-name tracking so folder names differing from YAML 'name' are never falsely evicted.
    - Canonical symlink containment via safe_resolve_skill_path.
    """

    def __init__(
        self,
        skills_roots: Optional[List[Path | str]] = None,
        skills_config_path: Optional[Path | str] = None,
        excluded_skills: Optional[Iterable[str]] = None,
        plugins_dir: Optional[Path | str] = None,
        config_json_path: Optional[Path | str] = None,
        pool_dir: Optional[Path | str] = None,
    ):
        self.excluded_skills: Set[str] = set(excluded_skills or [])
        self._root_to_plugin: Dict[Path, str] = {}

        if skills_roots is None:
            cfg_roots, cfg_excludes = load_skills_config(skills_config_path)
            self.excluded_skills.update(cfg_excludes)
            plugin_pairs = load_plugin_skill_roots(plugins_dir, config_json_path)
            plugin_roots: List[Path] = []
            for plugin_name, plugin_skills_dir in plugin_pairs:
                plugin_roots.append(plugin_skills_dir)
                if plugin_skills_dir.exists():
                    self._root_to_plugin[plugin_skills_dir.resolve()] = plugin_name
            pool_pairs = load_pool_skill_roots(pool_dir)
            pool_roots: List[Path] = []
            for pool_name, pool_skills_dir in pool_pairs:
                pool_roots.append(pool_skills_dir)
                if pool_skills_dir.exists():
                    resolved_pool = pool_skills_dir.resolve()
                    if resolved_pool not in self._root_to_plugin:
                        self._root_to_plugin[resolved_pool] = pool_name
            # Priority order: ~/.gemini/config/skills -> skills.json / ~/.agents/skills -> plugins -> pool -> builtin
            candidate_roots = [
                DEFAULT_SKILL_ROOTS[0],
                *cfg_roots,
                *DEFAULT_SKILL_ROOTS[1:-1],
                *plugin_roots,
                *pool_roots,
                DEFAULT_SKILL_ROOTS[-1],
            ]
        else:
            if skills_config_path is not None:
                _, cfg_excludes = load_skills_config(skills_config_path)
                self.excluded_skills.update(cfg_excludes)
            candidate_roots = [Path(r).expanduser() for r in skills_roots]

        self.skills_roots: List[Path] = []
        seen_resolved: Set[Path] = set()
        for p in candidate_roots:
            if p.exists():
                resolved = p.resolve()
                if resolved not in seen_resolved:
                    self.skills_roots.append(resolved)
                    seen_resolved.add(resolved)

        self._skills_by_name: Dict[str, SkillMetadata] = {}
        self._skills_by_category: Dict[str, List[SkillMetadata]] = defaultdict(list)
        self._tag_to_skills: Dict[str, Set[str]] = defaultdict(set)
        self._cached_mtimes: Dict[str, float] = {}
        self._cached_stat_sigs: Dict[str, Tuple[int, int]] = {}
        self._path_to_skill_name: Dict[str, str] = {}
        self._catalog_hash: Optional[str] = None
        self._snapshot_loaded: bool = False
        self._snapshot_path: Optional[Path] = self._compute_snapshot_cache_path()

    def _compute_snapshot_cache_path(self) -> Optional[Path]:
        """Return persistent compiled index snapshot path if disk caching is active."""
        if os.getenv("TAXONOMY_DISABLE_INDEX_CACHE", "").strip().lower() in {"1", "true", "yes"}:
            return None
        if os.getenv("PYTEST_CURRENT_TEST") and not os.getenv("TAXONOMY_HOME"):
            return None
        if not self.skills_roots:
            return None
        key_payload = json.dumps({
            "v": _INDEX_SNAPSHOT_VERSION,
            "roots": [str(r) for r in self.skills_roots],
            "excluded": sorted(self.excluded_skills),
        }, sort_keys=True)
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
        return get_taxonomy_home() / "cache" / f"index_snapshot_{digest}.json"

    def _load_disk_snapshot(self) -> bool:
        """Warm in-memory skill caches from persistent JSON snapshot before stat validation."""
        if self._snapshot_path is None or not self._snapshot_path.is_file():
            return False
        try:
            payload = json.loads(self._snapshot_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("version") != _INDEX_SNAPSHOT_VERSION:
                return False
            entries = payload.get("entries", [])
            if not isinstance(entries, list) or not entries:
                return False
            for item in entries:
                if not isinstance(item, dict):
                    continue
                path_str = item.get("path_str")
                skill_dict = item.get("skill")
                mtime = item.get("mtime")
                mtime_ns = item.get("mtime_ns")
                size = item.get("size")
                if not isinstance(path_str, str) or not isinstance(skill_dict, dict):
                    continue
                raw_path = skill_dict.get("path")
                meta = SkillMetadata(
                    name=str(skill_dict["name"]),
                    description=str(skill_dict["description"]),
                    category=str(skill_dict["category"]),
                    tags=list(skill_dict.get("tags", [])),
                    status=str(skill_dict.get("status", "active")),
                    priority=int(skill_dict.get("priority", 50)),
                    conflicts_with=list(skill_dict.get("conflicts_with", [])),
                    requires=list(skill_dict.get("requires", [])),
                    path=Path(raw_path) if raw_path else None,
                    mtime=float(skill_dict.get("mtime", 0.0)),
                    version=str(skill_dict.get("version", "1.0.0")),
                    content_hash=str(skill_dict.get("content_hash", "")),
                    trust_level=str(skill_dict.get("trust_level", "user")),
                    provenance=skill_dict.get("provenance"),
                    supported_agents=list(skill_dict.get("supported_agents", [])),
                    permissions=list(skill_dict.get("permissions", [])),
                    trigger_text=str(skill_dict.get("trigger_text", "")),
                )
                if meta.name in self.excluded_skills:
                    continue
                self._cached_mtimes[path_str] = float(mtime or meta.mtime)
                if isinstance(mtime_ns, int) and isinstance(size, int):
                    self._cached_stat_sigs[path_str] = (mtime_ns, size)
                self._path_to_skill_name[path_str] = meta.name
                self._skills_by_name[meta.name] = meta
            self._snapshot_loaded = bool(self._skills_by_name)
            return self._snapshot_loaded
        except Exception:
            self._skills_by_name.clear()
            self._cached_mtimes.clear()
            self._cached_stat_sigs.clear()
            self._path_to_skill_name.clear()
            return False

    def _save_disk_snapshot(self) -> None:
        """Persist parsed SkillMetadata snapshot atomically for sub-10ms cold startup."""
        if self._snapshot_path is None or not self._skills_by_name:
            return
        try:
            self._snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            entries = []
            for path_str, skill_name in sorted(self._path_to_skill_name.items()):
                meta = self._skills_by_name.get(skill_name)
                if meta is None:
                    continue
                sig = self._cached_stat_sigs.get(path_str)
                entries.append({
                    "path_str": path_str,
                    "mtime": self._cached_mtimes.get(path_str, meta.mtime),
                    "mtime_ns": sig[0] if sig else None,
                    "size": sig[1] if sig else None,
                    "skill": meta.to_dict(),
                })
            payload = {"version": _INDEX_SNAPSHOT_VERSION, "entries": entries}
            tmp_path = self._snapshot_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_path, self._snapshot_path)
        except Exception:
            pass

    def _register_parsed_skill(
        self,
        root: Path,
        p: Path,
        mtime: float,
        metadata: Optional[SkillMetadata],
        seen_skill_names: Set[str],
    ) -> None:
        """Store parsed skill metadata, disambiguating colliding names inside plugin roots."""
        if not metadata or metadata.name in self.excluded_skills:
            return
        plugin_name = self._root_to_plugin.get(root)
        if plugin_name and metadata.name in seen_skill_names:
            base_name = metadata.name
            disambiguated = f"{plugin_name}:{base_name}"
            suffix = 2
            while disambiguated in seen_skill_names:
                disambiguated = f"{plugin_name}:{base_name}-{suffix}"
                suffix += 1
            metadata.name = disambiguated

        path_key = str(p)
        self._cached_mtimes[path_key] = mtime
        self._path_to_skill_name[path_key] = metadata.name
        if metadata.name not in seen_skill_names:
            self._skills_by_name[metadata.name] = metadata
            seen_skill_names.add(metadata.name)

    def scan(self, force: bool = False) -> Dict[str, SkillMetadata]:
        """Scan skills roots and refresh the index where files have changed."""
        if not force and not self._cached_mtimes and not self._snapshot_loaded:
            self._load_disk_snapshot()

        seen_skill_names: Set[str] = set()
        seen_paths: Set[str] = set()
        changed = False
        # Tuple of (root, skill_md, current_mtime, current_sig)
        files_to_parse: List[Tuple[Path, Path, float, Tuple[int, int]]] = []
        parsed_sigs: Dict[str, Tuple[int, int]] = {}

        for root in self.skills_roots:
            if not root.is_dir():
                continue

            # Antigravity discovers skills at: <root>/<skill-name>/SKILL.md
            for entry in sorted(os.scandir(root), key=lambda e: e.name):
                if not entry.is_dir():
                    continue
                if entry.name in self.excluded_skills:
                    continue

                skill_path_str = os.path.join(entry.path, "SKILL.md")
                try:
                    st = os.stat(skill_path_str)
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    current_mtime = st.st_mtime
                    current_sig = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue

                seen_paths.add(skill_path_str)
                last_mtime = self._cached_mtimes.get(skill_path_str)
                last_sig = self._cached_stat_sigs.get(skill_path_str)
                cached_name = self._path_to_skill_name.get(skill_path_str)

                sig_changed = last_sig is not None and last_sig != current_sig
                if (
                    force
                    or last_mtime is None
                    or current_mtime != last_mtime
                    or sig_changed
                    or cached_name is None
                ):
                    files_to_parse.append((root, Path(skill_path_str), current_mtime, current_sig))
                    parsed_sigs[skill_path_str] = current_sig
                elif cached_name in seen_skill_names and root in self._root_to_plugin:
                    files_to_parse.append((root, Path(skill_path_str), current_mtime, current_sig))
                    parsed_sigs[skill_path_str] = current_sig
                else:
                    # Unchanged file: respect root precedence
                    if last_sig is None:
                        self._cached_stat_sigs[skill_path_str] = current_sig
                    if cached_name not in seen_skill_names and cached_name in self._skills_by_name:
                        seen_skill_names.add(cached_name)

        if files_to_parse:
            changed = True
            if len(files_to_parse) > 8:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as executor:
                    futures = [executor.submit(parse_skill_markdown, p, root) for root, p, _, _ in files_to_parse]
                    for (root, p, mtime, sig), f in zip(files_to_parse, futures):
                        self._cached_stat_sigs[str(p)] = sig
                        self._register_parsed_skill(root, p, mtime, f.result(), seen_skill_names)
            else:
                for root, p, mtime, sig in files_to_parse:
                    self._cached_stat_sigs[str(p)] = sig
                    self._register_parsed_skill(root, p, mtime, parse_skill_markdown(p, root), seen_skill_names)

        # Clean up deleted file path caches
        stale_paths = [p for p in self._cached_mtimes if p not in seen_paths]
        for p in stale_paths:
            self._cached_mtimes.pop(p, None)
            self._cached_stat_sigs.pop(p, None)
            self._path_to_skill_name.pop(p, None)

        # Evict deleted skills
        to_delete = [name for name in self._skills_by_name if name not in seen_skill_names]
        if to_delete:
            changed = True
            for name in to_delete:
                del self._skills_by_name[name]

        if changed or not self._skills_by_category:
            self._rebuild_indices()
        if (changed or stale_paths) and self._skills_by_name:
            self._save_disk_snapshot()

        return self._skills_by_name

    def _rebuild_indices(self) -> None:
        """Rebuild category and tag lookup tables from in-memory skills."""
        self._catalog_hash = None
        self._skills_by_category = defaultdict(list)
        self._tag_to_skills = defaultdict(set)

        for skill in self._skills_by_name.values():
            if skill.status == "deprecated":
                continue

            self._skills_by_category[skill.category].append(skill)
            for tag in skill.tags:
                self._tag_to_skills[tag].add(skill.name)

        # Sort each category by priority descending, then name ascending for deterministic tie-breaking
        for cat in self._skills_by_category:
            self._skills_by_category[cat].sort(key=lambda s: (-s.priority, s.name))

    def compute_catalog_hash(self) -> str:
        """Deterministic 16-hex digest of the active indexed skill catalog."""
        if self._catalog_hash is not None:
            return self._catalog_hash

        if not self._skills_by_name:
            self._catalog_hash = "empty_catalog000"
            return self._catalog_hash

        skills_summary = []
        for name in sorted(self._skills_by_name.keys()):
            s = self._skills_by_name[name]
            if s.status == "deprecated":
                continue
            skills_summary.append({
                "name": s.name,
                "category": s.category,
                "tags": sorted(s.tags),
                "priority": s.priority,
                "requires": sorted(s.requires),
                "conflicts_with": sorted(s.conflicts_with),
                "mtime": round(s.mtime, 2),
                "version": getattr(s, "version", "1.0.0"),
                "content_hash": getattr(s, "content_hash", ""),
            })

        if not skills_summary:
            self._catalog_hash = "empty_catalog000"
            return self._catalog_hash

        raw = json.dumps(skills_summary, sort_keys=True)
        self._catalog_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return self._catalog_hash

    def validate_dependency_dag(self) -> List[str]:
        """Validate that skill 'requires' dependencies form a strict DAG without circular loops."""
        dag = CategoryDAG()
        for skill in self._skills_by_name.values():
            for req in skill.requires:
                dag.add_alias(skill.name, req)
        return dag.validate_acyclic()

    def get_skill(self, name: str) -> Optional[SkillMetadata]:
        return self._skills_by_name.get(name)

    def get_by_category(self, category: str) -> List[SkillMetadata]:
        return self._skills_by_category.get(category, [])

    def get_categories(self) -> List[str]:
        return sorted(list(self._skills_by_category.keys()))

    def get_skills_for_tag(self, tag: str) -> List[SkillMetadata]:
        names = self._tag_to_skills.get(tag.lower(), set())
        return [self._skills_by_name[n] for n in names if n in self._skills_by_name]

    @property
    def all_skills(self) -> List[SkillMetadata]:
        return list(self._skills_by_name.values())
