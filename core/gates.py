"""Three coded gates on every answer: factuality, defensibility, refusal."""
import re

_NUM = re.compile(r"\d[\d,]*\.?\d*")


def numbers_in(text):
    out = set()
    for m in _NUM.findall(str(text)):
        m = m.replace(",", "").rstrip(".")
        if m:
            try:
                out.add(round(float(m), 4))
            except ValueError:
                pass
    return out


def factuality_gate(text, facts, forbidden=()):
    """Every number in the rationale must appear in the facts the tools returned.
    Terms in `forbidden` must not appear: they name claims the decision does not support."""
    low = text.lower()
    claimed = [t for t in forbidden if t in low]
    if claimed:
        return {"name": "Factuality", "passed": False,
                "detail": "The text makes a claim the decision does not support: " + ", ".join(claimed) + "."}
    allowed = set()
    for v in facts.values():
        allowed |= numbers_in(v)
    stray = sorted(n for n in numbers_in(text) if n not in allowed)
    if stray:
        shown = ", ".join(f"{n:,.2f}".rstrip("0").rstrip(".") for n in stray)
        return {"name": "Factuality", "passed": False,
                "detail": f"Numbers in the text with no source in the tool results: {shown}."}
    return {"name": "Factuality", "passed": True,
            "detail": "Every number in the text matches a tool result."}


def defensibility_gate(ok, detail_ok, detail_fail):
    return {"name": "Decision defensibility", "passed": bool(ok),
            "detail": detail_ok if ok else detail_fail}


def refusal_gate(missing):
    if missing:
        return {"name": "Evidence sufficiency", "passed": False,
                "detail": "Evidence is thin: " + "; ".join(missing) + ". Routed to a person."}
    return {"name": "Evidence sufficiency", "passed": True,
            "detail": "All required systems returned the fields the policy needs."}
