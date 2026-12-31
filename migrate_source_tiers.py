
import json
import shutil
from pathlib import Path
from datetime import datetime

from rag.source_discovery import SourceDiscovery
from rag.pipeline import DYNAMIC_INDEX_NAME, INDEX_DIR


def main():

    docs_path = INDEX_DIR / f"{DYNAMIC_INDEX_NAME}_documents.json"

    if not docs_path.exists():
        raise FileNotFoundError(f"Index documents not found: {docs_path}")

    # Backup existing metadata before modification.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = docs_path.with_name(
        f"{docs_path.stem}_backup_{timestamp}.json"
    )

    shutil.copy2(docs_path, backup_path)
    print(f"Backup created: {backup_path.name}")

    discovery = SourceDiscovery()

    with open(docs_path, "r", encoding="utf-8") as file:
        documents = json.load(file)

    updated = 0
    unchanged = 0
    skipped = 0

    for document in documents:

        metadata = document.get("metadata", {})
        url = metadata.get("source_url")
        symbol = metadata.get("symbol")

        if not url or not symbol:
            skipped += 1
            continue

        new_tier = discovery.get_source_tier(url, symbol)
        old_tier = metadata.get("source_tier")

        metadata["source_tier"] = new_tier

        if old_tier != new_tier:
            updated += 1
        else:
            unchanged += 1

    # Save updated metadata.
    with open(docs_path, "w", encoding="utf-8") as file:
        json.dump(
            documents,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nMigration completed.")
    print("Total chunks:", len(documents))
    print("Updated:", updated)
    print("Unchanged:", unchanged)
    print("Skipped:", skipped)

    # Display tier distribution.
    distribution = {}

    for document in documents:
        tier = document.get("metadata", {}).get("source_tier", 0)
        distribution[tier] = distribution.get(tier, 0) + 1

    print("\nSource tier distribution:")

    for tier, count in sorted(distribution.items()):
        print(f"Tier {tier}: {count} chunks")


if __name__ == "__main__":
    main()

