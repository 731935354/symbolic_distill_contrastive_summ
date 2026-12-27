"""Verify the released inputs and build the team's fixed dialogue-level split."""

import hashlib
import json

PROTOCOL = "rawr-2026-v2"
INPUT_HASHES = {
    "samsum_contrast_200.jsonl": "0d0ed8923cc2cd1066e58292b7d1f8c5b5af1fc68f67d4f127a66c2db5383020",
    "samsum.test.json": "020c2fc43360a2c5d4655cf32e818f2ca48c3511dcd3a0433b74ebae19e2061f",
}
TARGET_NAMES = ("human", "teacher_pos_0", "teacher_pos_1", "teacher_pos_2")


def normalize(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text")
    return text.replace("\r\n", "\n").strip()


def load_rows(root, name):
    raw = (root / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUT_HASHES[name]:
        raise ValueError(f"{name} does not match the project data hash")
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]


def build(data_root):
    augmented = load_rows(data_root, "samsum_contrast_200.jsonl")
    test = load_rows(data_root, "samsum.test.json")
    test_ids = [str(row["id"]) for row in test]
    if len(augmented) != 200 or len(test_ids) != 819 or len(set(test_ids)) != 819:
        raise ValueError("Expected 200 augmented rows and 819 unique test IDs")
    test_sources = {normalize(row["text"]): str(row["id"]) for row in test}
    retained, excluded = [], []
    for row_number, row in enumerate(augmented, start=1):
        source = normalize(row["dialogue"])
        dialogue_id = hashlib.sha256(f"{PROTOCOL}\n{source}".encode("utf-8")).hexdigest()
        if source in test_sources:
            excluded.append({
                "augmented_row": row_number,
                "test_id": test_sources[source],
                "dialogue_id": dialogue_id,
            })
            continue
        if len(row["summaries"]) != 3:
            raise ValueError(f"Expected three pairs in augmented row {row_number}")
        pairs = tuple((normalize(pair["pos"]), normalize(pair["neg"])) for pair in row["summaries"])
        retained.append({
            "id": dialogue_id,
            "dialogue": source,
            "targets": (normalize(row["reference_summary"]), *(pos for pos, _ in pairs)),
            "pairs": pairs,
        })
    if [(row["augmented_row"], row["test_id"]) for row in excluded] != [(38, "13809894")]:
        raise ValueError("Expected exactly the known overlap at augmented row 38")
    if len({row["id"] for row in retained}) != 199:
        raise ValueError("Expected 199 distinct eligible dialogues")
    retained.sort(key=lambda row: row["id"])
    splits = {"train": retained[:159], "dev": retained[159:179], "stress": retained[179:]}
    counts = {name: len(rows) for name, rows in splits.items()}
    counts.update(stress_pairs=sum(len(row["pairs"]) for row in splits["stress"]), test=len(test_ids))
    manifest = {
        "protocol": PROTOCOL,
        "source_files": INPUT_HASHES,
        "normalization": "replace CRLF with LF, then strip outer whitespace; preserve case/internal spacing",
        "splits": {name: [row["id"] for row in rows] for name, rows in splits.items()},
        "test_ids": test_ids,
        "excluded": excluded,
        "counts": counts,
    }
    return manifest, splits


def test_examples(data_root):
    return [
        {"id": str(row["id"]), "dialogue": normalize(row["text"]),
         "reference": normalize(row["summary"])}
        for row in load_rows(data_root, "samsum.test.json")
    ]
