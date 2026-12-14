"""Model access. One narrow job: write a plain-language rationale from facts the tools returned.

The agent never lets the model decide. The decision comes from tools and policy. The model only
explains, and a gate checks every number in its text against the facts before anything is released.
"""
import os

SYSTEM = (
    "You write short rationales for a decision an agent has already made from tool results. "
    "Use only the facts provided. Do not add, round or compute any number. "
    "If a fact is missing, say it is missing. Plain text, no markdown."
)


class LLM:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "mock").lower()
        self.model = os.getenv("LLM_MODEL") or None
        self._chat = None

    def _client(self):
        if self._chat is not None:
            return self._chat
        if self.provider == "openai":
            from langchain_openai import ChatOpenAI
            self._chat = ChatOpenAI(model=self.model or "gpt-4o-mini", temperature=0)
        elif self.provider == "openai_compatible":
            from langchain_openai import ChatOpenAI
            self._chat = ChatOpenAI(
                model=self.model or "local-model",
                base_url=os.getenv("OPENAI_BASE_URL"),
                api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
                temperature=0,
            )
        elif self.provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            self._chat = ChatAnthropic(model=self.model or "claude-sonnet-4-5", temperature=0)
        else:
            raise ValueError(f"Unknown provider {self.provider}")
        return self._chat

    def narrate(self, instruction, facts, template_text, simulate_error=False):
        """Return (text, source). source is 'llm' or 'template'."""
        if simulate_error:
            # Demonstrates the factuality gate: a fluent answer with a number no tool returned.
            return template_text + " The expected saving is 999,999,999 dollars.", "llm"
        if self.provider == "mock":
            return template_text, "template"
        lines = "\n".join(f"- {k}: {v}" for k, v in facts.items())
        prompt = f"{instruction}\n\nFacts:\n{lines}\n\nWrite the rationale now."
        try:
            reply = self._client().invoke([("system", SYSTEM), ("human", prompt)])
            return str(reply.content).strip(), "llm"
        except Exception as exc:  # network, key or quota problem: fall back, do not fail the run
            return template_text, f"template (model error: {type(exc).__name__})"
