import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_env(path):
    """Read KEY=VALUE lines from .env without needing a package. Existing environment values win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip())


_load_env(ROOT / ".env")

from core.audit import Store  # noqa: E402
from core.server import create_app, data_dir  # noqa: E402
from apps.service_recovery.spec import ServiceRecovery  # noqa: E402

spec = ServiceRecovery()
data_dir().mkdir(parents=True, exist_ok=True)
store = Store(str(data_dir() / "service_recovery.sqlite"))
app = create_app(spec, store)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
