"""Extract only training database Schema Cards; remote work requires an explicit run."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from bird_eval.schema_card import SchemaCard, save_schema_cards
from bird_eval.sft_data import validate_train_split_isolation

TRAIN_MANIFEST = Path("/app/configs/splits_manifest.json")
app = modal.App("bird-sql-extract-train-schemas")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface-hub", "pydantic>=2.9.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("bird_eval")
    .add_local_file("configs/splits_manifest.json", str(TRAIN_MANIFEST))
)
volumes = {"/adapters": modal.Volume.from_name("bird-adapters", create_if_missing=True)}


def _validate_db_id(db_id):
    if not db_id or db_id in {".", ".."} or any(c in db_id for c in "/\\\0"):
        raise ValueError("db_id must be a safe single path component")


@app.function(image=image, cpu=2, memory=4096, timeout=1800, max_containers=16)
def extract_single_train_db(
    db_id: str, repo_id: str = "prem-research/birdbench",
    max_sample_values: int = 3, max_value_len: int = 40,
) -> dict:
    _validate_db_id(db_id)
    validate_train_split_isolation([{"db_id": db_id}], TRAIN_MANIFEST)
    from huggingface_hub import hf_hub_download

    from bird_eval.schema_card import extract_schema_card, render_raw_ddl, render_schema_card

    with TemporaryDirectory() as tmpdir:
        sqlite_path = Path(hf_hub_download(
            repo_id=repo_id, filename=f"train/train_databases/{db_id}/{db_id}.sqlite",
            repo_type="dataset", local_dir=tmpdir,
        ))
        card = extract_schema_card(sqlite_path, db_id, max_sample_values=max_sample_values,
                                   max_value_len=max_value_len)
        return dict(db_id=db_id, card=card.model_dump(), raw_ddl_chars=len(render_raw_ddl(card)),
                    schema_card_chars=len(render_schema_card(card)), sqlite_bytes=sqlite_path.stat().st_size)


@app.function(image=image, volumes=volumes, timeout=600)
def save_schema_cards_volume(
    cards_raw: dict[str, dict], volume_path: str = "/adapters/datasets/sft_train_schema_cards.json",
):
    try:
        save_schema_cards({db: SchemaCard.model_validate(raw) for db, raw in cards_raw.items()}, Path(volume_path))
    finally:
        volumes["/adapters"].commit()


def run_extract_train_schemas(
    manifest_path=Path("configs/splits_manifest.json"),
    out_path=Path("data/processed/sft_train_schema_cards.json"), *,
    mapper=None, mirror_to_volume=False,
):
    splits = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["splits"]
    db_ids = sorted(splits["sft_train"]["db_ids"])
    if len(db_ids) != len(set(db_ids)):
        raise ValueError("Duplicate training database IDs in manifest")
    try:
        validate_train_split_isolation([{"db_id": db} for db in db_ids], manifest_path)
    except ValueError as exc:
        raise ValueError(f"Training database overlap with held-out splits: {exc}") from exc
    for db in db_ids:
        _validate_db_id(db)
    with (app.run() if mapper is None or mirror_to_volume else nullcontext()):
        results = list((mapper or extract_single_train_db.map)(db_ids))
        returned = [r["db_id"] for r in results]
        if len(returned) != len(set(returned)) or set(returned) != set(db_ids):
            raise ValueError("Extractor returned missing, duplicate, or unexpected database IDs")
        cards = {r["db_id"]: SchemaCard.model_validate(r["card"]) for r in results}
        if any(db != card.db_id for db, card in cards.items()):
            raise ValueError("Extractor returned a Schema Card for a different database")
        save_schema_cards(cards, Path(out_path))
        if mirror_to_volume:
            save_schema_cards_volume.remote({db: c.model_dump() for db, c in cards.items()})
    summary = dict(total_dbs=len(cards), largest_dbs=[
        dict(db_id=r["db_id"], estimated_schema_tokens=r["schema_card_chars"] / 4,
             raw_ddl_chars=r["raw_ddl_chars"], schema_card_chars=r["schema_card_chars"],
             sqlite_bytes=r["sqlite_bytes"])
        for r in sorted(results, key=lambda r: (-r["schema_card_chars"], r["db_id"]))[:10]
    ])
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", type=Path, default=Path("configs/splits_manifest.json"))
    parser.add_argument("--out-path", type=Path, default=Path("data/processed/sft_train_schema_cards.json"))
    parser.add_argument("--mirror-to-volume", action="store_true")
    run_extract_train_schemas(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
