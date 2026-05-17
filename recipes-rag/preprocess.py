#!/usr/bin/env python3
"""
Offline RAG preprocessing for recipe Firestore database.

For each recipe, uses Claude to:
  - Classify each ingredient as essential / supporting / optional
  - Normalize ingredient names to canonical search terms
  - Extract possible substitutes

Writes _rag_* fields back to the same Firestore document.
Resumable: reruns safely skip already-processed documents.

Usage:
    python preprocess.py
    python preprocess.py --dry-run          # print first 3 prompts, no writes
    python preprocess.py --reset            # clear _rag_* fields and reprocess all
"""

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import anthropic
import firebase_admin
from firebase_admin import credentials, firestore
from tqdm import tqdm

# ── Configuration — edit these ─────────────────────────────────────────────────
FIREBASE_CREDENTIALS_PATH = "serviceAccountKey.json"
RECIPES_COLLECTION = "recipes"
INGREDIENTS_FIELD = "ingredients"   # field name inside each recipe doc

MODEL = "claude-sonnet-4-5"
MAX_WORKERS = 5       # concurrent Anthropic API calls; stay under rate limits
PROCESSED_MARKER = "_rag_processed_at"
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# Static instructions go in a cache_control block — Anthropic caches this
# across all calls, cutting token costs ~80% for large batches.
CACHED_SYSTEM = """\
You are a culinary expert helping build a recipe search system.
Analyze a recipe and classify each ingredient by its role in the dish.

Classification rules:
- essential: the recipe cannot be made without this ingredient and it defines
  what the dish is. Examples: eggs in frittata, pasta in carbonara, chicken in
  chicken soup, flour in bread.
- supporting: contributes significantly to flavour or texture but the dish can
  survive a substitute or omission. Examples: a specific cheese variety, wine
  in a braise, a particular vegetable in a mixed stew.
- optional: garnish, "to taste" seasoning, finishing oil, purely decorative.

Normalization rules for normalized_name:
- Singular lowercase: "eggs" → "egg", "tomatoes" → "tomato"
- Remove prep notes: "garlic cloves, minced" → "garlic"
- Use general category: "roma tomatoes" → "tomato", "baby spinach" → "spinach"
- Keep meaningful distinctions: "lemon juice" ≠ "lemon", "coconut milk" ≠ "milk"
- No brand names: "Philadelphia cream cheese" → "cream cheese"

Always respond with ONLY valid JSON, no markdown fences, no other text.\
"""

USER_PROMPT_TEMPLATE = """\
Recipe: {recipe_name}

Ingredients:
{ingredients}

Return JSON with this exact structure:
{{
  "normalized_ingredients": [
    {{
      "original_name": "<name exactly as given>",
      "normalized_name": "<canonical lowercase singular form>",
      "classification": "essential | supporting | optional",
      "substitutes": ["<substitute1>", "<substitute2>"]
    }}
  ],
  "essential_names": ["<normalized names of essential ingredients only>"],
  "all_normalized_names": ["<all normalized names, used for search indexing>"]
}}\
"""


def format_ingredients(ingredients: list[dict]) -> str:
    lines = []
    for ing in ingredients:
        name = str(ing.get("name", "")).strip()
        amount = str(ing.get("amount", "")).strip()
        unit = str(ing.get("unit", "")).strip()
        parts = [p for p in [amount, unit, name] if p]
        lines.append("- " + " ".join(parts))
    return "\n".join(lines)


def classify_recipe(
    claude: anthropic.Anthropic,
    recipe_id: str,
    name: str,
    ingredients: list[dict],
) -> dict | None:
    prompt = USER_PROMPT_TEMPLATE.format(
        recipe_name=name,
        ingredients=format_ingredients(ingredients),
    )

    for attempt in range(3):
        try:
            response = claude.messages.create(
                model=MODEL,
                max_tokens=1500,
                system=[
                    {
                        "type": "text",
                        "text": CACHED_SYSTEM,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": prompt}],
            )
            return json.loads(response.content[0].text)

        except json.JSONDecodeError as e:
            raw = response.content[0].text if response else "<no response>"
            log.warning(f"{recipe_id} attempt {attempt + 1}: bad JSON — {e}\nRaw: {raw[:200]}")
            time.sleep(1)

        except anthropic.RateLimitError:
            wait = 5 * (2 ** attempt)
            log.warning(f"Rate limit hit, waiting {wait}s")
            time.sleep(wait)

        except anthropic.APIError as e:
            log.error(f"{recipe_id}: API error — {e}")
            return None

    log.error(f"{recipe_id}: failed after 3 attempts")
    return None


def process_one(
    db,
    claude: anthropic.Anthropic,
    doc_snapshot,
    dry_run: bool = False,
) -> tuple[str, bool]:
    recipe_id = doc_snapshot.id
    data = doc_snapshot.to_dict() or {}
    name = data.get("name", recipe_id)
    ingredients = data.get(INGREDIENTS_FIELD, [])

    if not ingredients:
        log.warning(f"{recipe_id} ({name!r}): no ingredients, skipping")
        return recipe_id, False

    result = classify_recipe(claude, recipe_id, name, ingredients)
    if result is None:
        return recipe_id, False

    if dry_run:
        log.info(f"[dry-run] {recipe_id} ({name!r}) → {json.dumps(result, indent=2)}")
        return recipe_id, True

    doc_snapshot.reference.update(
        {
            "_rag_essential_ingredients": result.get("essential_names", []),
            "_rag_all_normalized_ingredients": result.get("all_normalized_names", []),
            "_rag_ingredient_detail": result.get("normalized_ingredients", []),
            PROCESSED_MARKER: datetime.now(timezone.utc).isoformat(),
        }
    )
    return recipe_id, True


def clear_rag_fields(db) -> None:
    log.info("Clearing _rag_* fields from all documents…")
    batch = db.batch()
    count = 0
    for doc in db.collection(RECIPES_COLLECTION).stream():
        batch.update(
            doc.reference,
            {
                "_rag_essential_ingredients": firestore.DELETE_FIELD,
                "_rag_all_normalized_ingredients": firestore.DELETE_FIELD,
                "_rag_ingredient_detail": firestore.DELETE_FIELD,
                PROCESSED_MARKER: firestore.DELETE_FIELD,
            },
        )
        count += 1
        if count % 500 == 0:
            batch.commit()
            batch = db.batch()
    if count % 500 != 0:
        batch.commit()
    log.info(f"Cleared {count} documents")


def run(db, claude: anthropic.Anthropic, dry_run: bool = False) -> None:
    log.info("Streaming recipes from Firestore…")
    to_process = []
    skipped = 0

    for doc in db.collection(RECIPES_COLLECTION).stream():
        data = doc.to_dict() or {}
        if data.get(PROCESSED_MARKER):
            skipped += 1
        else:
            to_process.append(doc)

    log.info(
        f"{len(to_process)} to process, {skipped} already done "
        f"({'dry-run mode' if dry_run else f'{MAX_WORKERS} workers'})"
    )

    if not to_process:
        log.info("Nothing to do.")
        return

    if dry_run:
        for doc in to_process[:3]:
            process_one(db, claude, doc, dry_run=True)
        return

    ok = err = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(process_one, db, claude, doc): doc.id
            for doc in to_process
        }
        with tqdm(total=len(to_process), unit="recipe") as pbar:
            for future in as_completed(futures):
                _, success = future.result()
                if success:
                    ok += 1
                else:
                    err += 1
                pbar.set_postfix(ok=ok, err=err)
                pbar.update(1)

    log.info(f"Done — {ok} processed, {err} errors.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess recipes for RAG retrieval")
    parser.add_argument("--dry-run", action="store_true", help="Print output for first 3 recipes, no writes")
    parser.add_argument("--reset", action="store_true", help="Clear all _rag_* fields before reprocessing")
    args = parser.parse_args()

    cred = credentials.Certificate(FIREBASE_CREDENTIALS_PATH)
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    claude = anthropic.Anthropic()

    if args.reset:
        clear_rag_fields(db)

    run(db, claude, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
