"""Five autonomy levels. The result of a pilot is where you trust the agent, not go or no-go."""
import os

LEVELS = {
    1: "Inform: the agent shows evidence. A person decides and acts.",
    2: "Recommend: the agent recommends a decision. A person acts.",
    3: "Act with approval: the agent drafts the action. A person approves every action.",
    4: "Act within policy: the agent acts inside policy. Exceptions go to a person.",
    5: "Full autonomy: locked while regulated mode is on.",
}


def regulated():
    return os.getenv("REGULATED_MODE", "true").lower() == "true"


def effective_level(requested):
    if requested >= 5 and regulated():
        return 4, "Level 5 is capped at level 4 because regulated mode is on."
    return requested, ""


def action_mode(level, within_policy, gates_ok):
    """inform | recommend | queue_for_approval | execute | refer_to_person"""
    if not gates_ok:
        return "refer_to_person"
    if level <= 1:
        return "inform"
    if level == 2:
        return "recommend"
    if level == 3:
        return "queue_for_approval"
    return "execute" if within_policy else "queue_for_approval"
