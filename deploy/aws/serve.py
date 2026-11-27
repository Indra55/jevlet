import os
from pathlib import Path

import uvicorn

from jevlet.server import create_app


if __name__ == "__main__":
    threads = int(os.environ.get("JEVLET_THREADS", "2"))
    checkpoint = Path("/checkpoints") / os.environ["CHECKPOINT_NAME"]
    uvicorn.run(create_app(checkpoint, "cpu", threads), host="0.0.0.0", port=8080, limit_concurrency=24)
