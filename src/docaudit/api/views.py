"""Reading a document's state from its checkpoints."""

from docaudit.agent import thread_config
from docaudit.api.deps import Services
from docaudit.api.schemas import DocumentView


async def load_view(services: Services, document_id: str) -> DocumentView | None:
    """What the API knows about ``document_id``, or ``None`` if it was never submitted.

    The checkpointer is the source of truth: no separate "documents" table that could disagree.

    Returns ``None`` for an unknown document. ``status`` is ``waiting_for_human`` if the graph is
    paused at an interrupt, ``done`` if a record was written, and ``running`` otherwise (still
    going, or died half way: ``POST /documents/{id}/retry`` finishes it). ``usage`` comes from
    the tracker.
    """
    state = await services.graph.aget_state(thread_config(document_id))
    if not state.values:
        return None

    status = "running"
    if state.interrupts:
        status = "waiting_for_human"
    elif state.values.get("record"):
        status = "done"
    return DocumentView(
        document_id=document_id,
        status=status,
        decision=state.values.get("decision"),
        record=state.values.get("record"),
        usage=services.tracker.summary(document_id),
    )
