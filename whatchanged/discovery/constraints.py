"""Background knowledge constraints for causal discovery."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class BackgroundKnowledge:
    """
    Encode domain knowledge to constrain causal discovery.

    Examples:
        - "CPU usage cannot be caused by latency" → forbidden_edges
        - "Deploy always causes the observed changes" → required_edges
        - "Latency is always a root cause" → tier constraints
    """

    forbidden_edges: list[tuple[str, str]] = field(default_factory=list)
    required_edges: list[tuple[str, str]] = field(default_factory=list)
    tier_ordering: dict[str, int] = field(default_factory=dict)

    def forbid(self, cause: str, effect: str) -> None:
        """Forbid an edge from cause → effect."""
        self.forbidden_edges.append((cause, effect))
        logger.info("Forbidden edge: %s → %s", cause, effect)

    def require(self, cause: str, effect: str) -> None:
        """Require an edge from cause → effect."""
        self.required_edges.append((cause, effect))
        logger.info("Required edge: %s → %s", cause, effect)

    def set_tier(self, variable: str, tier: int) -> None:
        """Set temporal tier — lower tiers cannot be caused by higher tiers."""
        self.tier_ordering[variable] = tier

    def is_forbidden(self, cause: str, effect: str) -> bool:
        """Check if an edge is forbidden."""
        if (cause, effect) in self.forbidden_edges:
            return True
        # Tier constraint: higher tier cannot cause lower tier
        if cause in self.tier_ordering and effect in self.tier_ordering:
            if self.tier_ordering[cause] > self.tier_ordering[effect]:
                return True
        return False

    def is_required(self, cause: str, effect: str) -> bool:
        """Check if an edge is required."""
        return (cause, effect) in self.required_edges

    @classmethod
    def from_strings(cls, constraints: list[str]) -> BackgroundKnowledge:
        """
        Parse constraints from CLI-friendly strings.

        Format:
            "forbid cpu_usage -> latency"
            "require deploy -> error_rate"
            "tier cpu_usage=0 latency=1 error_rate=2"
        """
        bk = cls()
        for constraint in constraints:
            parts = constraint.strip().split()
            if not parts:
                continue
            cmd = parts[0].lower()
            if cmd == "forbid" and "->" in constraint:
                cause, _, effect = constraint.split("forbid", 1)[1].strip().partition("->")
                bk.forbid(cause.strip(), effect.strip())
            elif cmd == "require" and "->" in constraint:
                cause, _, effect = constraint.split("require", 1)[1].strip().partition("->")
                bk.require(cause.strip(), effect.strip())
            elif cmd == "tier":
                for pair in parts[1:]:
                    if "=" in pair:
                        var, tier = pair.split("=", 1)
                        bk.set_tier(var.strip(), int(tier.strip()))
        return bk
