"""Per-agent policy text (plan §4.2–4.3): shared rules plus only the sections an agent acts on.

The τ² airline policy is markdown: a preamble of general rules (current time, confirm before
writing, one tool call at a time, when to transfer) followed by `## ` sections. Every agent keeps
the preamble and "Domain Basic"; each specialist adds its own sections. A smaller prompt means
fewer rules to confuse (e.g. the Booking agent never reads the cancellation windows). If the
policy has an unexpected shape, the full text is used rather than risk dropping a rule.
"""

from __future__ import annotations

import re

POLICY_SECTIONS: dict[str, list[str]] = {
    "booking": ["Domain Basic", "Book flight", "Modify flight"],
    "cancellations": ["Domain Basic", "Cancel flight", "Refunds and Compensation"],
}

_SECTION = re.compile(r"^## (?!#)(.+?)\s*$", re.MULTILINE)


def split_policy(policy: str) -> tuple[str, dict[str, str]]:
    """(preamble, {section title: section text including its heading}), in document order."""
    matches = list(_SECTION.finditer(policy))
    if not matches:
        return policy, {}
    preamble = policy[: matches[0].start()].rstrip()
    sections = {}
    for match, nxt in zip(matches, [*matches[1:], None], strict=True):
        end = nxt.start() if nxt else len(policy)
        sections[match.group(1)] = policy[match.start() : end].rstrip()
    return preamble, sections


def policy_for(agent: str, policy: str) -> str:
    preamble, sections = split_policy(policy)
    wanted = POLICY_SECTIONS[agent]
    if not all(name in sections for name in wanted):
        return policy
    return "\n\n".join([preamble, *(sections[name] for name in wanted)]) + "\n"
