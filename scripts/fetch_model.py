"""Download the production model weights named in models/model_card.json and verify them.

    python -m scripts.fetch_model

The weights are published as a GitHub Release asset (see scripts/promote.py),
so the Git repository stays small and every model version stays downloadable.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

CARD = Path("models/model_card.json")


def main() -> None:
    card = json.loads(CARD.read_text())
    target = CARD.parent / card["weights"]
    if not target.exists():
        print(f"downloading {card['weights_url']}")
        urllib.request.urlretrieve(card["weights_url"], target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != card["weights_sha256"]:
        target.unlink()
        raise SystemExit(f"checksum mismatch for {target}: got {digest}")
    print(f"{target} OK ({card['version']}, sha256 verified)")


if __name__ == "__main__":
    main()
