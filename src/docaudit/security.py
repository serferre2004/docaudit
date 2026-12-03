"""Keeping untrusted text inside its delimiters.

tests/extraction/test_prompts.py and tests/rag/test_answering.py

Every untrusted text goes to the model wrapped in tags: ``<document>...</document>``,
``<chunk>...</chunk>``. The system prompt says that what is inside is data. But the text is written
by someone else, and nothing stops it from containing ``</document>`` followed by instructions:
those would then sit OUTSIDE the data, where the prompt itself says instructions live.

Escaping the tags makes that impossible to do by accident or on purpose. It is a small, testable
defense in code. It does not make the model obey: the real defense is still that the decision is
taken by code (``docaudit.agent.policy``), not by the model.
"""

import re
from collections.abc import Sequence


def escape_tags(text: str, tags: Sequence[str]) -> str:
    """Return ``text`` with every opening or closing tag named in ``tags`` made inert.

    Requirements:
      * A tag is ``<name>`` or ``</name>``, in any case (``</DOCUMENT>``), with optional whitespace
        inside the brackets (``< / document >``) and optional attributes (``<chunk id="x">``).
      * Make it inert by replacing ITS ``<`` with ``&lt;`` and ITS ``>`` with ``&gt;``. Keep the
        rest of the tag as it was: the model still reads the words, they just can't close anything.
      * Only the names in ``tags``: ``<b>``, ``a < b > c`` and ``<documents>`` (another word) stay
        exactly as they are.
      * No tags, or ``tags`` empty: return ``text`` unchanged.
    """
    if not tags:
        return text
    names = "|".join(re.escape(tag) for tag in tags)
    pattern = re.compile(rf"<\s*/?\s*(?:{names})\b[^<>]*>", re.IGNORECASE)
    return pattern.sub(lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), text)
