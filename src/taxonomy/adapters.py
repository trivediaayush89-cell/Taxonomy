"""Universal Agent Integration Adapters & Hook Formatting Contracts (ISS-27).

Provides host-independent integration adapters for:
- Claude Code (UserPromptSubmit hook JSON/stdout format)
- Cursor / Windsurf (context prompt and rule injection)
- Model Context Protocol (MCP tools and dynamic prompts)
- OpenAI / Anthropic tool calling definitions
- Google Antigravity & Gemini CLI instruction tags
- Generic JSON / Markdown progressive disclosure contracts
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
from typing import Any, Dict, List, Optional

from taxonomy.models import ResolutionResult, SkillMetadata


@dataclass
class AdapterPayload:
    """Universal dispatch payload container."""

    agent: str
    prompt: str
    resolution: ResolutionResult
    additional_context: str
    raw_payload: Dict[str, Any] = field(default_factory=dict)
    selected_skill_names: List[str] = field(default_factory=list)
    candidate_summaries: List[Dict[str, Any]] = field(default_factory=list)
    instruction_bodies: Dict[str, str] = field(default_factory=dict)
    shadow_mode: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": self.agent,
            "prompt": self.prompt,
            "selected_skills": self.selected_skill_names,
            "additional_context": self.additional_context,
            "raw_payload": self.raw_payload,
            "candidate_summaries": self.candidate_summaries,
            "instruction_bodies": self.instruction_bodies,
            "shadow_mode": self.shadow_mode,
            "resolution": self.resolution.to_dict(),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def build_progressive_context(
    result: ResolutionResult,
    fallback_candidates: Optional[List[SkillMetadata]] = None,
) -> str:
    """Build progressive disclosure markdown instructions.

    Rules:
    - If gate says don't route and no skills selected: return empty string (0 token tax).
    - If shadow mode: return empty string (non-disruptive, does not alter prompt).
    - For selected skills: retrieve Level-3 full instructions from SKILL.md.
    - For runner-up candidates: inject Level-2 summary cards so the agent has
      recovery awareness if requirements evolve during conversation.
    """
    if result.shadow_mode:
        return ""

    if not result.selected_skills:
        return ""

    sections: List[str] = []

    # Level 3: Full instructions for active selected specialist skills
    for s in result.selected_skills:
        instructions = s.get_full_instructions()
        sec = [
            f"# Active Specialist Skill: {s.name} [{s.category}]",
            f"**Description**: {s.description}",
            f"**Priority**: {s.priority} | **Trust**: {s.trust_level} | **Version**: {s.version}",
        ]
        if s.tags:
            sec.append(f"**Tags**: {', '.join(s.tags)}")
        if instructions:
            sec.append(f"\n## Instructions\n{instructions}")
        sections.append("\n".join(sec))

    # Level 2: Summary cards for alternative / fallback candidates if available
    if fallback_candidates:
        alt_cards: List[str] = []
        sel_names = {sel.name for sel in result.selected_skills}
        for alt in fallback_candidates:
            if alt.name in sel_names or getattr(alt, "status", "active") == "deprecated":
                continue
            card = alt.to_summary()
            alt_cards.append(
                f"- **{card['name']}** [{card['category']}]: {card['description']}"
            )
            if len(alt_cards) >= 3:
                break
        if alt_cards:
            sections.append(
                "## Alternative Available Specialists (Activate on Request)\n" + "\n".join(alt_cards)
            )

    return "\n\n---\n\n".join(sections)


class BaseAgentAdapter(ABC):
    """Abstract base class for all host agent adapters."""

    agent_name: str = "base"
    aliases: List[str] = []

    @abstractmethod
    def build_payload(
        self,
        result: ResolutionResult,
        prompt: str,
        fallback_candidates: Optional[List[SkillMetadata]] = None,
    ) -> AdapterPayload:
        """Transform ResolutionResult into the agent's native payload."""
        pass

    def format_output(self, payload: AdapterPayload, as_json: bool = False) -> str:
        """Format the payload for CLI output or stdout hook consumption."""
        if as_json or payload.raw_payload:
            return json.dumps(payload.raw_payload, indent=2)
        return payload.additional_context

    def format_hook_response(
        self,
        result: ResolutionResult,
        prompt: str = "",
        fallback_candidates: Optional[List[SkillMetadata]] = None,
    ) -> Dict[str, Any]:
        """Convenience helper returning a unified hook dictionary with 'instructions'."""
        payload = self.build_payload(result, prompt, fallback_candidates)
        resp = payload.to_dict()
        resp["instructions"] = payload.additional_context
        return resp


class ClaudeCodeAdapter(BaseAgentAdapter):
    """Adapter for Claude Code CLI hooks (UserPromptSubmit hook contract)."""

    agent_name = "claude"
    aliases = ["claude-code", "claude_code", "claudecode"]

    def build_payload(
        self,
        result: ResolutionResult,
        prompt: str,
        fallback_candidates: Optional[List[SkillMetadata]] = None,
    ) -> AdapterPayload:
        context = build_progressive_context(result, fallback_candidates)
        selected_names = [s.name for s in result.selected_skills]
        shadow_names = [s.name for s in result.shadow_skills]

        # Claude Code UserPromptSubmit hook structure
        raw_payload = {
            "hookSpecificOutput": {
                "additionalContext": context,
                "continue": True,
                "suppressOutput": False,
            },
            "taxonomy": {
                "tier": result.gate.tier,
                "should_route": result.gate.should_route,
                "confidence": result.confidence,
                "confidence_score": round(result.confidence_score, 2),
                "margin": round(result.margin, 2),
                "primary_skill": result.primary_skill,
                "selected_skills": selected_names,
                "shadow_mode": result.shadow_mode,
                "shadow_skills": shadow_names,
                "attribution_id": result.attribution_id,
                "catalog_hash": result.catalog_hash,
                "config_hash": result.config_hash,
                "total_latency_ms": round(result.total_latency_ms, 3),
            },
        }

        summaries = [s.to_summary() for s in (fallback_candidates or [])]
        bodies = {s.name: s.get_full_instructions() for s in result.selected_skills}

        return AdapterPayload(
            agent=self.agent_name,
            prompt=prompt,
            resolution=result,
            additional_context=context,
            raw_payload=raw_payload,
            selected_skill_names=selected_names,
            candidate_summaries=summaries,
            instruction_bodies=bodies,
            shadow_mode=result.shadow_mode,
        )


class CursorAdapter(BaseAgentAdapter):
    """Adapter for Cursor and Windsurf editors (.cursorrules / context injection)."""

    agent_name = "cursor"
    aliases = ["windsurf", "cursor-editor", "windsurf-editor"]

    def build_payload(
        self,
        result: ResolutionResult,
        prompt: str,
        fallback_candidates: Optional[List[SkillMetadata]] = None,
    ) -> AdapterPayload:
        context = build_progressive_context(result, fallback_candidates)
        selected_names = [s.name for s in result.selected_skills]
        shadow_names = [s.name for s in result.shadow_skills]

        rules = []
        for s in result.selected_skills:
            rules.append(f"Follow conventions from skill '{s.name}' ({s.description})")

        raw_payload = {
            "system_prompt_addition": context,
            "rules": rules,
            "skills_loaded": selected_names,
            "tier": result.gate.tier,
            "confidence": result.confidence,
            "shadow_mode": result.shadow_mode,
            "shadow_skills": shadow_names,
            "catalog_hash": result.catalog_hash,
        }

        summaries = [s.to_summary() for s in (fallback_candidates or [])]
        bodies = {s.name: s.get_full_instructions() for s in result.selected_skills}

        return AdapterPayload(
            agent=self.agent_name,
            prompt=prompt,
            resolution=result,
            additional_context=context,
            raw_payload=raw_payload,
            selected_skill_names=selected_names,
            candidate_summaries=summaries,
            instruction_bodies=bodies,
            shadow_mode=result.shadow_mode,
        )


class MCPAdapter(BaseAgentAdapter):
    """Adapter for Model Context Protocol (MCP) dynamic tool & prompt routers."""

    agent_name = "mcp"
    aliases = ["model-context-protocol", "mcp-server", "mcptools"]

    def build_payload(
        self,
        result: ResolutionResult,
        prompt: str,
        fallback_candidates: Optional[List[SkillMetadata]] = None,
    ) -> AdapterPayload:
        context = build_progressive_context(result, fallback_candidates)
        selected_names = [s.name for s in result.selected_skills]
        shadow_names = [s.name for s in result.shadow_skills]

        tools = []
        prompts = []
        for s in result.selected_skills:
            tools.append({
                "name": s.name.replace("-", "_"),
                "description": s.description,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "description": f"Action to perform using {s.name}"},
                        "payload": {"type": "string", "description": "Code or prompt snippet"},
                    },
                    "required": ["action"],
                },
            })
            prompts.append({
                "name": f"skill_{s.name.replace('-', '_')}",
                "description": f"Activate {s.name} specialist instructions",
                "arguments": [],
            })

        raw_payload = {
            "tools": tools,
            "prompts": prompts,
            "context": context,
            "meta": {
                "tier": result.gate.tier,
                "confidence": result.confidence,
                "confidence_score": round(result.confidence_score, 2),
                "attribution_id": result.attribution_id,
                "catalog_hash": result.catalog_hash,
                "shadow_mode": result.shadow_mode,
                "shadow_skills": shadow_names,
            },
        }

        summaries = [s.to_summary() for s in (fallback_candidates or [])]
        bodies = {s.name: s.get_full_instructions() for s in result.selected_skills}

        return AdapterPayload(
            agent=self.agent_name,
            prompt=prompt,
            resolution=result,
            additional_context=context,
            raw_payload=raw_payload,
            selected_skill_names=selected_names,
            candidate_summaries=summaries,
            instruction_bodies=bodies,
            shadow_mode=result.shadow_mode,
        )


class OpenAIAdapter(BaseAgentAdapter):
    """Adapter for OpenAI and Anthropic function calling and tool schemas."""

    agent_name = "openai"
    aliases = ["anthropic", "chatgpt", "openai-functions", "anthropic-tools"]

    def build_payload(
        self,
        result: ResolutionResult,
        prompt: str,
        fallback_candidates: Optional[List[SkillMetadata]] = None,
    ) -> AdapterPayload:
        context = build_progressive_context(result, fallback_candidates)
        selected_names = [s.name for s in result.selected_skills]
        shadow_names = [s.name for s in result.shadow_skills]

        tools = []
        for s in result.selected_skills:
            tools.append({
                "type": "function",
                "function": {
                    "name": s.name.replace("-", "_"),
                    "description": s.description,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "input": {"type": "string", "description": f"Execution input for {s.name}"}
                        },
                        "required": ["input"],
                    },
                },
            })

        raw_payload = {
            "tools": tools,
            "system_message": {
                "role": "system",
                "content": context if context else "You are an AI engineering assistant.",
            },
            "meta": {
                "tier": result.gate.tier,
                "confidence": result.confidence,
                "shadow_mode": result.shadow_mode,
                "shadow_skills": shadow_names,
                "attribution_id": result.attribution_id,
            },
        }

        summaries = [s.to_summary() for s in (fallback_candidates or [])]
        bodies = {s.name: s.get_full_instructions() for s in result.selected_skills}

        return AdapterPayload(
            agent=self.agent_name,
            prompt=prompt,
            resolution=result,
            additional_context=context,
            raw_payload=raw_payload,
            selected_skill_names=selected_names,
            candidate_summaries=summaries,
            instruction_bodies=bodies,
            shadow_mode=result.shadow_mode,
        )


class AntigravityAdapter(BaseAgentAdapter):
    """Adapter for Google Antigravity & Gemini CLI environment."""

    agent_name = "antigravity"
    aliases = ["agy", "gemini-cli", "gemini"]

    def build_payload(
        self,
        result: ResolutionResult,
        prompt: str,
        fallback_candidates: Optional[List[SkillMetadata]] = None,
    ) -> AdapterPayload:
        context = build_progressive_context(result, fallback_candidates)
        selected_names = [s.name for s in result.selected_skills]
        shadow_names = [s.name for s in result.shadow_skills]

        raw_payload = {
            "framework": "antigravity",
            "tier": result.gate.tier,
            "confidence": result.confidence,
            "confidence_score": round(result.confidence_score, 2),
            "selected_skills": selected_names,
            "shadow_mode": result.shadow_mode,
            "shadow_skills": shadow_names,
            "attribution_id": result.attribution_id,
            "catalog_hash": result.catalog_hash,
            "config_hash": result.config_hash,
            "instructions": context,
        }

        summaries = [s.to_summary() for s in (fallback_candidates or [])]
        bodies = {s.name: s.get_full_instructions() for s in result.selected_skills}

        return AdapterPayload(
            agent=self.agent_name,
            prompt=prompt,
            resolution=result,
            additional_context=context,
            raw_payload=raw_payload,
            selected_skill_names=selected_names,
            candidate_summaries=summaries,
            instruction_bodies=bodies,
            shadow_mode=result.shadow_mode,
        )

    def format_output(self, payload: AdapterPayload, as_json: bool = False) -> str:
        if as_json:
            return json.dumps(payload.raw_payload, indent=2)
        if not payload.additional_context:
            return "(No skills dispatched - gate bypassed or shadow mode active)"
        return (
            "<instructions source=\"taxonomy-dispatcher\">\n"
            + payload.additional_context
            + "\n</instructions>"
        )


def _skill_md_posix_path(skill: SkillMetadata) -> Optional[str]:
    if not skill.path:
        return None
    skill_file = skill.path if skill.path.name == "SKILL.md" else skill.path / "SKILL.md"
    return skill_file.as_posix()


def _compact_one_line(text: str, max_chars: int = 100) -> str:
    """Normalize whitespace into a single readable line truncated cleanly at a word boundary."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    cut = cleaned[: max_chars - 3].rstrip()
    if " " in cut and cut.rfind(" ") >= max_chars // 2:
        cut = cut[: cut.rfind(" ")]
    return cut + "..."


def build_antigravity_hook_context(
    result: ResolutionResult,
    fallback_candidates: Optional[List[SkillMetadata]] = None,
    shortlist_candidates: Optional[List[SkillMetadata]] = None,
    max_total_bytes: int = 10000,
    max_single_skill_bytes: int = 4500,
    max_shortlist_items: int = 5,
    max_shortlist_bytes: int = 1400,
    suppress_body_skills: Optional[set[str]] = None,
    preloaded_bodies: Optional[Dict[str, str]] = None,
    cluster_map: Optional[Dict[str, str]] = None,
) -> str:
    """Build confidence-aware, byte-bounded progressive disclosure instructions for Antigravity hooks."""
    if result.shadow_mode or result.abstained:
        return ""

    dispatch_mode = getattr(result, "dispatch_mode", "direct")
    if dispatch_mode == "abstain":
        return ""

    if dispatch_mode == "shortlist":
        raw_pool: List[SkillMetadata] = []
        seen: set[str] = set()
        source_list = (
            shortlist_candidates
            if shortlist_candidates is not None
            else [*result.selected_skills, *(fallback_candidates or [])]
        )
        for cand in source_list:
            if cand.name in seen or getattr(cand, "status", "active") == "deprecated":
                continue
            seen.add(cand.name)
            raw_pool.append(cand)

        if not raw_pool:
            return ""

        from taxonomy.semantic_brain import deduplicate_siblings
        ordered_names = deduplicate_siblings(
            [c.name for c in raw_pool],
            limit=max_shortlist_items,
            max_per_cluster=2,
            cluster_map=cluster_map,
        )
        by_name = {c.name: c for c in raw_pool}
        pool = [by_name[n] for n in ordered_names if n in by_name]

        rel_margin = float(getattr(result, "relative_margin", 0.0))
        header = (
            f"<taxonomy-shortlist tier=\"T{result.gate.tier}\" confidence=\"{result.confidence}\" "
            f"margin=\"{result.margin:.2f}\" rel_margin=\"{rel_margin:.2f}\">\n"
            "Close match — pick the best fit using full context and call read_file(\"<path>\") only if needed:\n"
        )
        footer = "</taxonomy-shortlist>"
        used_bytes = len((header + footer).encode("utf-8"))
        lines: List[str] = []

        for idx, cand in enumerate(pool, start=1):
            cand_path = _skill_md_posix_path(cand)
            prov = f" ({cand.provenance})" if getattr(cand, "provenance", None) else ""
            path_part = f" -> `{cand_path}`" if cand_path else ""
            # Prefer richer 115-char summary, degrading gracefully to 70 chars if byte ceiling approaches
            summary = _compact_one_line(cand.description, 115)
            line = f"{idx}. `{cand.name}` [{cand.category}]{prov}: {summary}{path_part}\n"
            line_bytes = len(line.encode("utf-8"))
            if (used_bytes + line_bytes) > max_shortlist_bytes and lines:
                shorter = _compact_one_line(cand.description, 70)
                line = f"{idx}. `{cand.name}` [{cand.category}]{prov}: {shorter}{path_part}\n"
                line_bytes = len(line.encode("utf-8"))
            if (used_bytes + line_bytes) <= max_shortlist_bytes or not lines:
                lines.append(line)
                used_bytes += line_bytes
            else:
                break

        return header + "".join(lines) + footer

    if not result.selected_skills:
        return ""

    header = (
        f"<taxonomy-dispatch tier=\"T{result.gate.tier}\" confidence=\"{result.confidence}\" mode=\"direct\">\n"
        "Follow these active specialist skills (ordered prerequisites -> lead -> verification)."
    )
    footer = "\n</taxonomy-dispatch>"
    used_bytes = len((header + footer).encode("utf-8"))
    parts: List[str] = [header]
    suppressed = suppress_body_skills or set()

    for s in result.selected_skills:
        skill_path = _skill_md_posix_path(s)
        prov = f" ({s.provenance})" if getattr(s, "provenance", None) else ""
        desc_compact = _compact_one_line(s.description, 220)
        meta_lines = [
            f"\n\n### Active Skill: `{s.name}` [{s.category}]{prov}",
            f"- **Description**: {desc_compact}",
        ]
        if skill_path:
            meta_lines.append(f"- **Path**: `{skill_path}`")
        meta_block = "\n".join(meta_lines)

        if s.name in suppressed and skill_path:
            pointer = f"{meta_block}\n- **Runbook**: Already loaded earlier in this session (`read_file(\"{skill_path}\")` if needed)."
            pointer_bytes = len(pointer.encode("utf-8"))
            if (used_bytes + pointer_bytes) <= max_total_bytes or len(parts) == 1:
                parts.append(pointer)
                used_bytes += pointer_bytes
            continue

        if preloaded_bodies is not None and s.name in preloaded_bodies:
            instructions = preloaded_bodies[s.name]
        else:
            instructions = s.get_full_instructions()
            if preloaded_bodies is not None:
                preloaded_bodies[s.name] = instructions
        body_bytes = len(instructions.encode("utf-8")) if instructions else 0
        inline_block = f"{meta_block}\n\n{instructions}" if instructions else meta_block
        inline_bytes = len(inline_block.encode("utf-8"))

        if instructions and body_bytes <= max_single_skill_bytes and (used_bytes + inline_bytes) <= max_total_bytes:
            parts.append(inline_block)
            used_bytes += inline_bytes
        else:
            pointer = (
                f"{meta_block}\n- **Runbook**: Read full runbook before acting: `read_file(\"{skill_path}\")`"
                if skill_path
                else meta_block
            )
            pointer_bytes = len(pointer.encode("utf-8"))
            if (used_bytes + pointer_bytes) <= max_total_bytes or len(parts) == 1:
                parts.append(pointer)
                used_bytes += pointer_bytes

    if fallback_candidates:
        sel_names = {sel.name for sel in result.selected_skills}
        fb_lines: List[str] = []
        for alt in fallback_candidates:
            if alt.name in sel_names or getattr(alt, "status", "active") == "deprecated":
                continue
            alt_path = _skill_md_posix_path(alt)
            loc = f" (`{alt_path}`)" if alt_path else ""
            alt_desc = _compact_one_line(alt.description, 90)
            fb_lines.append(f"- **{alt.name}** [{alt.category}]: {alt_desc}{loc}")
            if len(fb_lines) >= 3:
                break
        if fb_lines:
            fb_block = "\n\n### Runner-Up Specialists (Read on Request)\n" + "\n".join(fb_lines)
            fb_bytes = len(fb_block.encode("utf-8"))
            if (used_bytes + fb_bytes) <= max_total_bytes:
                parts.append(fb_block)

    parts.append(footer)
    return "".join(parts)


class AntigravityHookAdapter(BaseAgentAdapter):
    """Adapter emitting native Antigravity PreInvocation hooks.json JSON payloads."""

    agent_name = "antigravity-hook"
    aliases = ["agy-hook", "antigravity-pre-invocation"]

    def build_payload(
        self,
        result: ResolutionResult,
        prompt: str,
        fallback_candidates: Optional[List[SkillMetadata]] = None,
        shortlist_candidates: Optional[List[SkillMetadata]] = None,
        suppress_body_skills: Optional[set[str]] = None,
        cluster_map: Optional[Dict[str, str]] = None,
    ) -> AdapterPayload:
        bodies: Dict[str, str] = {}
        context = build_antigravity_hook_context(
            result,
            fallback_candidates=fallback_candidates,
            shortlist_candidates=shortlist_candidates,
            suppress_body_skills=suppress_body_skills,
            preloaded_bodies=bodies,
            cluster_map=cluster_map,
        )
        selected_names = [s.name for s in result.selected_skills]

        raw_payload: Dict[str, Any] = {}
        if context:
            raw_payload = {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": context,
                        }
                    }
                ],
                "terminationBehavior": "",
            }

        summaries = [s.to_summary() for s in (fallback_candidates or [])]

        return AdapterPayload(
            agent=self.agent_name,
            prompt=prompt,
            resolution=result,
            additional_context=context,
            raw_payload=raw_payload,
            selected_skill_names=selected_names,
            candidate_summaries=summaries,
            instruction_bodies=bodies,
            shadow_mode=result.shadow_mode,
        )

    def format_output(self, payload: AdapterPayload, as_json: bool = False) -> str:
        return json.dumps(payload.raw_payload or {}, indent=2)


class GenericAdapter(BaseAgentAdapter):
    """Standard generic JSON / Markdown progressive disclosure adapter."""

    agent_name = "generic"
    aliases = ["json", "markdown", "default"]

    def build_payload(
        self,
        result: ResolutionResult,
        prompt: str,
        fallback_candidates: Optional[List[SkillMetadata]] = None,
    ) -> AdapterPayload:
        context = build_progressive_context(result, fallback_candidates)
        selected_names = [s.name for s in result.selected_skills]
        shadow_names = [s.name for s in result.shadow_skills]

        summaries = [s.to_summary() for s in (fallback_candidates or [])]
        bodies = {s.name: s.get_full_instructions() for s in result.selected_skills}

        raw_payload = {
            "prompt": prompt,
            "resolution": result.to_dict(),
            "selected_skills": selected_names,
            "shadow_mode": result.shadow_mode,
            "shadow_skills": shadow_names,
            "context": context,
        }

        return AdapterPayload(
            agent=self.agent_name,
            prompt=prompt,
            resolution=result,
            additional_context=context,
            raw_payload=raw_payload,
            selected_skill_names=selected_names,
            candidate_summaries=summaries,
            instruction_bodies=bodies,
            shadow_mode=result.shadow_mode,
        )


_ADAPTER_REGISTRY: Dict[str, BaseAgentAdapter] = {
    "claude": ClaudeCodeAdapter(),
    "cursor": CursorAdapter(),
    "mcp": MCPAdapter(),
    "openai": OpenAIAdapter(),
    "antigravity": AntigravityAdapter(),
    "antigravity-hook": AntigravityHookAdapter(),
    "generic": GenericAdapter(),
}

# Alias mapping
_ALIAS_MAP: Dict[str, str] = {}
for name, adapter in _ADAPTER_REGISTRY.items():
    _ALIAS_MAP[name.lower()] = name
    for alias in adapter.aliases:
        _ALIAS_MAP[alias.lower()] = name


def get_adapter(name: Optional[str] = None) -> BaseAgentAdapter:
    """Retrieve an agent adapter by name or alias (defaults to ClaudeCodeAdapter)."""
    if not name:
        return _ADAPTER_REGISTRY["claude"]
    clean = str(name).strip().lower()
    canonical = _ALIAS_MAP.get(clean)
    if canonical and canonical in _ADAPTER_REGISTRY:
        return _ADAPTER_REGISTRY[canonical]
    # Fallback to generic adapter
    return _ADAPTER_REGISTRY["generic"]


def list_supported_adapters() -> List[str]:
    """Return sorted list of canonical supported adapter names."""
    return sorted(list(_ADAPTER_REGISTRY.keys()))
