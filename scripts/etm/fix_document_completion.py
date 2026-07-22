"""
Due to requiring a minimum document length, the test_1 and test_2 halves
of the SoupNuts dataset are not aligned. This script fixes that by renaming
the original files with a "_orig" suffix and creating new files with the
same names as the original ones, but only containing the documents that are
present in both halves.
"""

import json
from pathlib import Path

import scipy.sparse as sp

from mechanistic_topic_models.config import BASE_PATH

DATA_SOURCE = "news20"

BASE_DIR = Path(BASE_PATH / "data" / "soup_nuts" / DATA_SOURCE)
TRAIN_DIR = BASE_DIR / "all_15k_txt"
TEST_DIRNAME = "all_15k_test_{half}_v2"


def load_half(half: int):
    test_dir = BASE_DIR / TEST_DIRNAME.format(half=half)
    dtm = sp.load_npz(test_dir / "train.dtm.npz")
    with open(test_dir / "train.metadata.jsonl", "r", encoding="utf-8") as f:
        # Build a mapping from document id (filename) to its index
        indexed_filenames = {
            fn: i for i, fn in enumerate([json.loads(line)["id"] for line in f])
        }
    return dtm, indexed_filenames


def main():
    test_1_dtm, test_1_filenames = load_half(1)
    test_2_dtm, test_2_filenames = load_half(2)

    # Determine the common filenames (documents present in both halves)
    kept_indices_1, kept_indices_2, kept_filenames = [], [], []
    for filename, index in test_1_filenames.items():
        if filename in test_2_filenames:
            kept_indices_1.append(index)
            kept_indices_2.append(test_2_filenames[filename])
            kept_filenames.append(filename)

    # Subset the DTM matrices to only include the common documents.
    new_test_1_dtm = test_1_dtm[kept_indices_1].tocsr()
    new_test_2_dtm = test_2_dtm[kept_indices_2].tocsr()

    # Save the new DTM matrices.
    sp.save_npz(TRAIN_DIR / "test_1.dtm.npz", new_test_1_dtm)
    sp.save_npz(TRAIN_DIR / "test_2.dtm.npz", new_test_2_dtm)

    # Prepare the new metadata: one JSON line per kept filename.
    new_metadata_lines = [json.dumps({"id": filename}) for filename in kept_filenames]
    new_metadata_content = "\n".join(new_metadata_lines) + "\n"

    metadata_file = TRAIN_DIR / "test_12.metadata.jsonl"
    with open(metadata_file, "w", encoding="utf-8") as f:
        f.write(new_metadata_content)

    print(f"[{DATA_SOURCE}] Done!")


if __name__ == "__main__":
    main()
