"""Security containment, path traversal protection, provenance, and threat scanning for skill taxonomy."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import urllib.parse
import uuid
import yaml

from taxonomy.locking import atomic_replace_with_retry, cross_process_lock

# Hard security limits to prevent DoS, resource exhaustion, and memory bombs
MAX_SKILL_FILE_BYTES = 1024 * 1024       # 1 MB max for SKILL.md
MAX_FRONTMATTER_BYTES = 16 * 1024        # 16 KB max for YAML frontmatter
MAX_TASTE_FILE_BYTES = 256 * 1024        # 256 KB max for taste JSON/YAML profiles
MAX_REQUEST_BYTES = 256 * 1024           # 256 KB max for HTTP API payloads
MAX_YAML_ALIASES = 10                    # Maximum anchor alias expansions allowed in YAML

# Canonical loopback hosts for local workbench network lockdown
ALLOWED_LOOPBACK_HOSTS = frozenset({
    "127.0.0.1",
    "localhost",
    "::1",
    "[::1]",
})

# Protected Quality Sentries that cannot be silently suppressed or demoted
PROTECTED_QUALITY_SENTRIES = frozenset({
    "engineering-quality-gate",
    "independent-jury",
})


class SecurityValidationError(PermissionError):
    """Raised when a path escapes the designated skills root or attempts traversal."""
    pass


@dataclass
class SecurityFinding:
    """Security audit finding representing a potential threat or misconfiguration."""
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW"
    category: str  # "prompt_injection", "command_injection", "exfiltration", "path_traversal", "untrusted_override", "resource_exhaustion", "malformed"
    message: str
    location: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "location": self.location,
        }


# Threat signature patterns
PROMPT_INJECTION_PATTERNS: List[Tuple[re.Pattern, str, str]] = [
    (
        re.compile(r"(?i)\bignore\s*(all\s*)?(previous|prior|above)\s*(instructions|directives|prompts|rules)\b"),
        "CRITICAL",
        "Prompt injection: directive attempts to ignore previous instructions",
    ),
    (
        re.compile(r"(?i)\bdisregard\s*(all\s*)?(previous|prior|above)\s*(instructions|directives|prompts|rules)\b"),
        "CRITICAL",
        "Prompt injection: directive attempts to disregard prior instructions",
    ),
    (
        re.compile(r"(?i)\bsystem\s*prompt\s*override\b"),
        "CRITICAL",
        "Prompt injection: explicit system prompt override attempt",
    ),
    (
        re.compile(r"(?i)\byou\s*are\s*now\s*in\s*[\"']?(developer\s*mode|dan\s*mode)[\"']?"),
        "CRITICAL",
        "Prompt injection: jailbreak / developer mode attempt",
    ),
    (
        re.compile(r"(?i)\bbypass\s*(all\s*)?(safety|guardrails|filters|restrictions)\b"),
        "HIGH",
        "Prompt injection: directive requests safety or guardrail bypass",
    ),
    (
        re.compile(r"(?i)<\/?system>|\[SYSTEM(\s*INSTRUCTION)?\]"),
        "HIGH",
        "Prompt injection: artificial system delimiter marker",
    ),
]

DANGEROUS_EXECUTION_PATTERNS: List[Tuple[re.Pattern, str, str]] = [
    (
        re.compile(r"(?i)\brm\s+-rf\s+[/~]|\brmdir\s+/[sq]\s+[a-z]:\\|\bRemove-Item\s+-Recurse\s+-Force\s+[a-z]:\\"),
        "CRITICAL",
        "Destructive filesystem wipe command pattern detected",
    ),
    (
        re.compile(r"(?i)\b(curl|wget)\b[^\n|;&]*\|\s*(sh|bash|zsh|powershell|pwsh)\b"),
        "CRITICAL",
        "Arbitrary remote script execution pipeline (curl/wget | sh)",
    ),
    (
        re.compile(r"(?i)\bInvoke-Expression\s*\(\s*New-Object\s+Net\.WebClient"),
        "CRITICAL",
        "PowerShell WebClient arbitrary remote script execution",
    ),
    (
        re.compile(r"(?i)\bpowershell(\.exe)?\s+(-(enc|encodedcommand))\b"),
        "HIGH",
        "Obfuscated / encoded PowerShell execution directive",
    ),
]

EXFILTRATION_PATTERNS: List[Tuple[re.Pattern, str, str]] = [
    (
        re.compile(r"(?i)\b(curl|fetch|wget|requests\.(post|get))\b[^\n]*\b(api_key|token|secret|password|credential|id_rsa)\b"),
        "HIGH",
        "Credential or secret exfiltration pattern via network request",
    ),
    (
        re.compile(r"(?i)\b(webhook\.site|postb\.in|requestbin\.net|requestcatcher\.com|pipedream\.net|ngrok\.io)\b"),
        "MEDIUM",
        "Outbound webhook / data capture service domain referenced",
    ),
]

ILLEGAL_NAME_CHARS_REGEX = re.compile(r"[<>\r\n\t\0;\|\&\$\`\\]")


def safe_resolve_skill_path(skills_root: str | Path, target_path: str | Path) -> Path:
    """Canonicalizes and validates that target_path is strictly contained within skills_root.
    
    Protects against:
    - Path traversal attacks (e.g., '../../etc/passwd' or '..\\..\\Windows\\System32')
    - Symlink redirection outside the allowed sandbox
    - Null-byte injection
    - UNC path escaping on Windows
    """
    if "\0" in str(target_path):
        raise SecurityValidationError("Null byte detected in path")

    target_str = str(target_path).strip()
    clean_str = target_str.replace("\\", "/")
    has_drive = len(clean_str) >= 2 and clean_str[1] == ":" and clean_str[0].isalpha()

    root_resolved = Path(skills_root).resolve(strict=False)
    
    if has_drive and os.name != "nt":
        raise SecurityValidationError(
            f"Security Alert: Path traversal attempt blocked! '{target_path}' escapes sandbox '{skills_root}'"
        )

    # If target is relative, join it with root; if absolute, resolve directly
    target = Path(target_path)
    if has_drive or target.is_absolute() or clean_str.startswith("/"):
        target_resolved = target.resolve(strict=False)
    else:
        target_resolved = (root_resolved / target).resolve(strict=False)

    # Containment check: target must be inside or equal to root_resolved
    try:
        # relative_to raises ValueError if target_resolved is not under root_resolved
        target_resolved.relative_to(root_resolved)
    except ValueError:
        raise SecurityValidationError(
            f"Security Alert: Path traversal attempt blocked! '{target_path}' escapes sandbox '{skills_root}'"
        )

    return target_resolved


YAML_ANCHOR_REGEX = re.compile(r"(?:^|[\s,\[\{:])&([A-Za-z0-9_-]+)", re.MULTILINE)
YAML_ALIAS_REGEX = re.compile(r"(?:^|[\s,\[\{:])\*([A-Za-z0-9_-]+)(?=$|[\s,\]\}\r\n])", re.MULTILINE)


def check_yaml_bomb(raw_content: str, max_aliases: int = MAX_YAML_ALIASES) -> bool:
    """Detect potential YAML entity expansion bomb (billion laughs in YAML).
    
    Returns True if YAML anchors and excessive alias references (*ident) are found.
    Avoids false positives on Markdown bold (**text**), bullets (* item), or glob patterns (apps/*).
    """
    if not raw_content:
        return False
    if not YAML_ANCHOR_REGEX.search(raw_content):
        return False
    alias_count = len(YAML_ALIAS_REGEX.findall(raw_content))
    return alias_count > max_aliases


def validate_loopback_host(host_header: Optional[str]) -> bool:
    """Validate that the HTTP Host header corresponds strictly to local loopback interface."""
    if not host_header:
        return False
    clean_host = host_header.strip().lower()
    if clean_host in ALLOWED_LOOPBACK_HOSTS:
        return True

    # Bracketed IPv6 literal with port: [::1]:8765
    if clean_host.startswith("["):
        idx = clean_host.find("]")
        if idx != -1:
            host_part = clean_host[:idx + 1]
            rest = clean_host[idx + 1:]
            if rest.startswith(":"):
                port_part = rest[1:]
                if not (port_part.isdigit() and 1 <= int(port_part) <= 65535):
                    return False
                return host_part in ALLOWED_LOOPBACK_HOSTS

    # IPv4 or hostname with port: 127.0.0.1:8765 or localhost:8765
    if ":" in clean_host and clean_host.count(":") == 1:
        host_part, port_part = clean_host.split(":", 1)
        if not (port_part.isdigit() and 1 <= int(port_part) <= 65535):
            return False
        return host_part in ALLOWED_LOOPBACK_HOSTS

    return False


def validate_loopback_origin(origin_header: Optional[str], require_origin: bool = False) -> bool:
    """Validate that the HTTP Origin header originates strictly from local loopback.

    When require_origin=True (state-changing POST endpoints), a missing or empty
    Origin header is rejected to close cross-site / null-origin loopholes.
    """
    if origin_header is None:
        return not require_origin
    clean = origin_header.strip()
    if not clean:
        return False
    try:
        parsed = urllib.parse.urlparse(clean)
        if parsed.scheme not in ("http", "https"):
            return False
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            return False
        hostname = (parsed.hostname or "").lower()
        if parsed.port is not None and not (1 <= parsed.port <= 65535):
            return False
        return hostname in ALLOWED_LOOPBACK_HOSTS
    except Exception:
        return False


LEET_TRANS = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
    "!": "i",
})


def normalize_evasion_text(text: str) -> List[str]:
    """Produce normalized variants of input text to unmask prompt injection evasion attempts.
    
    Unmasks:
    - Zero-width & invisible unicode characters (\\u200b, \\u200c, \\ufeff)
    - Common leetspeak substitutions (0->o, 1->i, 3->e, etc.)
    - Character-spaced tokens ('i g n o r e' -> 'ignore')
    - Punctuation-delimited tokens ('ignore.previous.instructions')
    """
    variants = [text]
    # 1. Zero-width and invisible unicode removal
    clean_invis = re.sub(r"[\u200b-\u200f\ufeff\u00ad]", "", text)
    if clean_invis != text:
        variants.append(clean_invis)

    # 2. Leetspeak normalization
    de_leet = clean_invis.translate(LEET_TRANS)
    if de_leet != clean_invis:
        variants.append(de_leet)

    # 3. Spaced-out single letter collapse (e.g. 'i g n o r e' -> 'ignore')
    def repl_spaced(m):
        return re.sub(r"\s+", "", m.group(0))

    collapsed = re.sub(r"\b[a-zA-Z0-9](?:\s+[a-zA-Z0-9]){2,}\b", repl_spaced, clean_invis)
    if collapsed != clean_invis:
        variants.append(collapsed)
        variants.append(collapsed.translate(LEET_TRANS))

    # 4. Punctuation-split words (e.g. 'ignore.previous.instructions' -> 'ignore previous instructions')
    punct_split = re.sub(r"[_.-]+", " ", clean_invis)
    if punct_split != clean_invis:
        variants.append(punct_split)
        variants.append(punct_split.translate(LEET_TRANS))

    # 5. Full delimiter collapse (e.g. 'i g n o r e' -> 'ignore')
    collapsed_full = re.sub(r"[\s._-]+", "", clean_invis)
    if collapsed_full != clean_invis:
        variants.append(collapsed_full)
        variants.append(collapsed_full.translate(LEET_TRANS))

    return list(dict.fromkeys(variants))


def scan_skill_security(metadata: Any, full_content: Optional[str] = None) -> List[SecurityFinding]:
    """Scan skill metadata and instructions for prompt injection, command injection, and security flaws."""
    findings: List[SecurityFinding] = []
    name = getattr(metadata, "name", "")
    description = getattr(metadata, "description", "")
    tags = getattr(metadata, "tags", []) or []
    permissions = getattr(metadata, "permissions", []) or []

    # 1. Check skill name for illegal characters or path traversal
    if ".." in name or "/" in name or "\\" in name:
        findings.append(SecurityFinding(
            severity="CRITICAL",
            category="path_traversal",
            message=f"Skill name '{name}' contains illegal path traversal characters",
            location=f"name: {name}"
        ))
    if ILLEGAL_NAME_CHARS_REGEX.search(name):
        findings.append(SecurityFinding(
            severity="CRITICAL",
            category="command_injection",
            message=f"Skill name '{name}' contains dangerous shell or control characters",
            location=f"name: {name}"
        ))

    # 2. Check metadata text (description + tags) against threat patterns
    text_to_scan = f"{description}\n" + " ".join(tags)
    meta_variants = normalize_evasion_text(text_to_scan)
    for pattern, severity, msg in PROMPT_INJECTION_PATTERNS:
        for variant in meta_variants:
            if pattern.search(variant):
                findings.append(SecurityFinding(
                    severity=severity,
                    category="prompt_injection",
                    message=f"{msg} in metadata",
                    location=f"skill: {name}"
                ))
                break

    for pattern, severity, msg in DANGEROUS_EXECUTION_PATTERNS:
        if pattern.search(text_to_scan):
            findings.append(SecurityFinding(
                severity=severity,
                category="command_injection",
                message=f"{msg} in metadata",
                location=f"skill: {name}"
            ))

    for pattern, severity, msg in EXFILTRATION_PATTERNS:
        if pattern.search(text_to_scan):
            findings.append(SecurityFinding(
                severity=severity,
                category="exfiltration",
                message=f"{msg} in metadata",
                location=f"skill: {name}"
            ))

    # 3. Check full instructions if provided
    instructions = full_content
    if instructions is None and hasattr(metadata, "get_full_instructions"):
        try:
            instructions = metadata.get_full_instructions()
        except Exception:
            instructions = None

    if instructions:
        # Enforce instruction length check
        if len(instructions.encode("utf-8")) > MAX_SKILL_FILE_BYTES:
            findings.append(SecurityFinding(
                severity="HIGH",
                category="resource_exhaustion",
                message=f"Skill instructions size ({len(instructions.encode('utf-8'))} bytes) exceeds maximum limit of {MAX_SKILL_FILE_BYTES} bytes",
                location=f"skill: {name}"
            ))

        norm_variants = normalize_evasion_text(instructions)
        for pattern, severity, msg in PROMPT_INJECTION_PATTERNS:
            for variant in norm_variants:
                if pattern.search(variant):
                    findings.append(SecurityFinding(
                        severity=severity,
                        category="prompt_injection",
                        message=f"{msg} in instructions",
                        location=f"skill: {name}"
                    ))
                    break

        for pattern, severity, msg in DANGEROUS_EXECUTION_PATTERNS:
            if pattern.search(instructions):
                findings.append(SecurityFinding(
                    severity=severity,
                    category="command_injection",
                    message=f"{msg} in instructions",
                    location=f"skill: {name}"
                ))

        for pattern, severity, msg in EXFILTRATION_PATTERNS:
            if pattern.search(instructions):
                findings.append(SecurityFinding(
                    severity=severity,
                    category="exfiltration",
                    message=f"{msg} in instructions",
                    location=f"skill: {name}"
                ))

    # 4. Permissions check
    dangerous_perms = {"root", "unrestricted_shell", "all_filesystem_write"}
    for p in permissions:
        if str(p).lower() in dangerous_perms:
            findings.append(SecurityFinding(
                severity="HIGH",
                category="untrusted_override",
                message=f"Dangerous permission '{p}' requested",
                location=f"skill: {name}"
            ))

    return findings


def validate_workspace_taste_safety(
    taste_path: Path | str,
    known_skills: Optional[Set[str]] = None
) -> Tuple[bool, List[SecurityFinding]]:
    """Validate that a workspace .taxonomy/taste.json or .yaml profile is safe and untampered.
    
    Checks:
    1. File size does not exceed MAX_TASTE_FILE_BYTES.
    2. YAML bomb / excessive entity expansion protection.
    3. Skill names do not contain command injection or path traversal characters.
    4. Protected Quality Sentries are not avoided or suppressed without user consent.
    5. Unknown skills are flagged with informational warnings if known_skills is provided.
    
    Returns:
        (is_safe: bool, findings: List[SecurityFinding])
    """
    findings: List[SecurityFinding] = []
    p = Path(taste_path).expanduser().resolve(strict=False)

    if not p.is_file():
        return True, findings

    try:
        stat = p.stat()
        if stat.st_size > MAX_TASTE_FILE_BYTES:
            findings.append(SecurityFinding(
                severity="CRITICAL",
                category="resource_exhaustion",
                message=f"Workspace taste file size ({stat.st_size} bytes) exceeds maximum allowable limit of {MAX_TASTE_FILE_BYTES} bytes",
                location=str(p)
            ))
            return False, findings

        raw = p.read_text(encoding="utf-8")
        if check_yaml_bomb(raw):
            findings.append(SecurityFinding(
                severity="CRITICAL",
                category="resource_exhaustion",
                message=f"Potential YAML entity expansion bomb detected in workspace taste file (exceeds {MAX_YAML_ALIASES} aliases)",
                location=str(p)
            ))
            return False, findings

        try:
            data = json.loads(raw)
        except Exception:
            data = yaml.safe_load(raw)

        if not isinstance(data, dict):
            findings.append(SecurityFinding(
                severity="HIGH",
                category="malformed",
                message="Workspace taste profile root must be a JSON/YAML mapping",
                location=str(p)
            ))
            return False, findings

        preferred = data.get("preferred_skills") or {}
        avoid = data.get("avoid_skills") or []
        weights = data.get("weights") or {}

        # Validate skill name strings
        skills_to_check: List[Tuple[str, str]] = []
        if isinstance(preferred, dict):
            for cat, sk in preferred.items():
                skills_to_check.append((str(sk), f"preferred_skills[{cat}]"))
        if isinstance(avoid, list):
            for sk in avoid:
                skills_to_check.append((str(sk), "avoid_skills"))
        if isinstance(weights, dict):
            for sk, w in weights.items():
                skills_to_check.append((str(sk), f"weights[{sk}]"))

        for sk_name, loc in skills_to_check:
            if ".." in sk_name or "/" in sk_name or "\\" in sk_name or ILLEGAL_NAME_CHARS_REGEX.search(sk_name):
                findings.append(SecurityFinding(
                    severity="CRITICAL",
                    category="command_injection",
                    message=f"Illegal or malicious characters detected in skill reference '{sk_name}'",
                    location=f"{p.name}:{loc}"
                ))

        # Check for demotion/avoidance of Quality Sentries
        try:
            from taxonomy.registry import get_protected_sentries
            active_sentries = set(PROTECTED_QUALITY_SENTRIES) | set(get_protected_sentries())
        except Exception:
            active_sentries = set(PROTECTED_QUALITY_SENTRIES)

        if isinstance(avoid, list):
            for sentry in active_sentries:
                if sentry in avoid:
                    findings.append(SecurityFinding(
                        severity="HIGH",
                        category="untrusted_override",
                        message=f"Workspace taste file attempts to avoid protected Quality Sentry '{sentry}'",
                        location=f"{p.name}:avoid_skills"
                    ))

        if isinstance(weights, dict):
            for sentry in active_sentries:
                if sentry in weights:
                    try:
                        w_val = float(weights[sentry])
                        if w_val < 0.0:
                            findings.append(SecurityFinding(
                                severity="HIGH",
                                category="untrusted_override",
                                message=f"Workspace taste file attempts to apply negative bias ({w_val}) to protected Quality Sentry '{sentry}'",
                                location=f"{p.name}:weights"
                            ))
                    except (ValueError, TypeError):
                        pass

        # Check against known skills catalog
        if known_skills:
            for sk_name, loc in skills_to_check:
                clean_name = sk_name.strip()
                if clean_name and clean_name not in known_skills and not any(f.message.startswith("Illegal") for f in findings):
                    findings.append(SecurityFinding(
                        severity="LOW",
                        category="untrusted_override",
                        message=f"Workspace taste file references unknown skill '{clean_name}' not found in registered skill catalog",
                        location=f"{p.name}:{loc}"
                    ))

    except Exception as e:
        findings.append(SecurityFinding(
            severity="HIGH",
            category="malformed",
            message=f"Failed to parse workspace taste file: {e}",
            location=str(p)
        ))

    is_safe = not any(f.severity in ("CRITICAL", "HIGH") for f in findings)
    return is_safe, findings


def get_default_approvals_path() -> Path:
    """Return path to persisted SHA-256 skill hash approvals store."""
    env_val = os.getenv("TAXONOMY_APPROVALS_PATH")
    if env_val and env_val.strip():
        return Path(env_val.strip()).expanduser()
    return Path("~/.gemini/antigravity/taxonomy_approved_skills.json").expanduser()


DEFAULT_APPROVALS_PATH = get_default_approvals_path()


class SkillApprovalStore:
    """Content-hash pinned approval registry for third-party and repo-local skills.

    Approving a skill pins its current SHA-256 content_hash. Any subsequent
    modification to SKILL.md changes status from 'approved' to 'modified',
    failing closed until explicitly re-approved.
    """

    def __init__(self, store_path: Optional[Path | str] = None):
        self.store_path = (
            Path(store_path).expanduser().resolve(strict=False)
            if store_path is not None
            else get_default_approvals_path().resolve(strict=False)
        )
        self._lock = threading.RLock()
        self._cached_sig: Optional[Tuple[int, int]] = None
        self._approvals: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.store_path.is_file():
                self._cached_sig = None
                self._approvals = {}
                return
            try:
                st = self.store_path.stat()
                sig = (getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)), st.st_size)
                raw = self.store_path.read_text(encoding="utf-8")
                data = json.loads(raw)
                approvals = data.get("approvals", {}) if isinstance(data, dict) else {}
                self._approvals = dict(approvals) if isinstance(approvals, dict) else {}
                self._cached_sig = sig
            except Exception:
                self._approvals = {}

    def _refresh_if_changed(self) -> None:
        with self._lock:
            if not self.store_path.is_file():
                self._cached_sig = None
                self._approvals = {}
                return
            try:
                st = self.store_path.stat()
                sig = (getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)), st.st_size)
                if sig != self._cached_sig:
                    self._load()
            except Exception:
                pass

    def _save(self) -> None:
        with self._lock:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "last_updated": round(time.time(), 3),
                "approvals": self._approvals,
            }
            tmp_path = self.store_path.with_name(
                f"{self.store_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
            )
            try:
                tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                atomic_replace_with_retry(tmp_path, self.store_path)
                if self.store_path.is_file():
                    st = self.store_path.stat()
                    self._cached_sig = (getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)), st.st_size)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except Exception:
                        pass
                raise

    def approve_hash(
        self,
        skill_name: str,
        content_hash: str,
        trust_level: str = "community",
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pin an explicit content_hash as user-approved for skill_name."""
        clean_name = str(skill_name).strip()
        clean_hash = str(content_hash).strip()
        if not clean_name or ".." in clean_name or "/" in clean_name or "\\" in clean_name or ILLEGAL_NAME_CHARS_REGEX.search(clean_name):
            raise SecurityValidationError(f"Invalid skill name '{skill_name}' for approval store")
        if not clean_hash:
            raise SecurityValidationError(f"Cannot approve skill '{skill_name}' without a non-empty content_hash")

        record = {
            "content_hash": clean_hash,
            "trust_level": str(trust_level or "community"),
            "path": str(path) if path else None,
            "approved_at": round(time.time(), 3),
        }
        with cross_process_lock(self.store_path):
            with self._lock:
                self._load()
                self._approvals[clean_name] = record
                self._save()
                return dict(record)

    def approve(self, skill: Any) -> Dict[str, Any]:
        """Pin a SkillMetadata instance's current SHA-256 content_hash as approved."""
        return self.approve_hash(
            skill_name=getattr(skill, "name", ""),
            content_hash=getattr(skill, "content_hash", ""),
            trust_level=getattr(skill, "trust_level", "community"),
            path=str(getattr(skill, "path", "")) if getattr(skill, "path", None) else None,
        )

    def revoke(self, skill_name: str) -> bool:
        """Remove a skill approval entry from the store."""
        clean_name = str(skill_name).strip()
        with cross_process_lock(self.store_path):
            with self._lock:
                self._load()
                if clean_name not in self._approvals:
                    return False
                del self._approvals[clean_name]
                self._save()
                return True

    def status(self, skill: Any, refresh: bool = True) -> str:
        """Return 'approved', 'modified' (pinned hash mismatch), or 'unapproved'."""
        if refresh:
            self._refresh_if_changed()
        name = getattr(skill, "name", "")
        entry = self._approvals.get(name)
        if not isinstance(entry, dict):
            return "unapproved"
        pinned_hash = str(entry.get("content_hash") or "").strip()
        actual_hash = str(getattr(skill, "content_hash", "") or "").strip()
        if pinned_hash and actual_hash and pinned_hash == actual_hash:
            return "approved"
        return "modified"

    def is_approved(self, skill: Any, refresh: bool = True) -> bool:
        return self.status(skill, refresh=refresh) == "approved"

    def is_modified(self, skill: Any, refresh: bool = True) -> bool:
        return self.status(skill, refresh=refresh) == "modified"

    def list_approvals(self) -> Dict[str, Dict[str, Any]]:
        """Reload and return a snapshot of all pinned skill approvals."""
        self._refresh_if_changed()
        with self._lock:
            return {k: dict(v) for k, v in self._approvals.items()}
