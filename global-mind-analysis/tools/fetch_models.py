"""Download the three pretrained language models once, at pinned revisions, into models/ (gitignored),
and write models/MODELS.json: sources, revisions, licences and SHA-256 fingerprints of every file.

Run once from the project folder:  .venv/bin/python tools/fetch_models.py
After that, the notebook loads everything from models/ with no network (HF_HUB_OFFLINE=1).

Pinning:
- The two Hugging Face models are downloaded at the exact commit hashes written below (also in PROVENANCE.md),
  so a fresh copy of the project gets the same files, never a newer version.
- GloVe comes from the gensim-data release `glove-wiki-gigaword-300`; gensim's downloader checks its MD5,
  and this script checks the archive's SHA-256 against the recorded one. The vectors are then saved in gensim's native format
  (models/glove-wiki-gigaword-300.kv), which loads in seconds instead of parsing the text file.
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MANIFEST = MODELS / "MODELS.json"
HF_CACHE = MODELS / "huggingface"
os.environ["GENSIM_DATA_DIR"] = str(MODELS / "gensim-data")          # must be set before gensim.downloader is imported

# (repository, pinned commit). The commits were current on 2026-11-29; they are also recorded in PROVENANCE.md §3.
HF_MODELS = {
    "bert-base-uncased": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"),
    "all-mpnet-base-v2": ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130"),
}
GLOVE_ARCHIVE_SHA256 = "0a7aebbe49097dc6e5ffff7a25e9aa20181a6e862050ca68bd2f36e056739e00"
# Only the PyTorch weights and the files needed to load them; other frameworks' copies are skipped.
HF_IGNORE = ["onnx/*", "openvino/*", "coreml/*", "*.h5", "*.msgpack", "*.ot", "flax_model*", "tf_model*",
             "pytorch_model.bin", "model.onnx", "*.tflite"]
GLOVE = "glove-wiki-gigaword-300"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    from huggingface_hub import model_info, snapshot_download
    import gensim
    import gensim.downloader as gensim_api
    from gensim.models import KeyedVectors

    MODELS.mkdir(exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"models": {}}

    for name, (repo, revision) in HF_MODELS.items():
        info = model_info(repo, revision=revision)
        assert info.sha == revision, (name, info.sha, revision)
        path = Path(snapshot_download(repo, revision=revision, cache_dir=HF_CACHE, ignore_patterns=HF_IGNORE))
        files = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*")) if p.is_file()}
        card = info.card_data.to_dict() if info.card_data else {}
        manifest["models"][name] = {
            "source": f"https://huggingface.co/{repo}", "repo": repo, "revision": revision,
            "licence (model card)": card.get("license"), "local_path": str(path.relative_to(ROOT)),
            "files_sha256": files, "bytes": sum((path / f).stat().st_size for f in files),
        }
        print(f"{name}: revision {revision}, {len(files)} files, {manifest['models'][name]['bytes'] / 1e6:.0f} MB")

    glove_info = gensim_api.info(GLOVE)
    kv_path = MODELS / f"{GLOVE}.kv"
    if not kv_path.exists():
        vectors = gensim_api.load(GLOVE)                            # downloads once, checks MD5, parses (slow)
        vectors.save(str(kv_path))
    archive = next((MODELS / "gensim-data" / GLOVE).glob("*.gz"))
    assert sha256(archive) == GLOVE_ARCHIVE_SHA256, "the GloVe archive differs from the one recorded in PROVENANCE.md"
    vectors = KeyedVectors.load(str(kv_path), mmap="r")
    manifest["models"]["glove"] = {
        "source": "gensim-data release " + GLOVE, "gensim_version": gensim.__version__,
        "description": glove_info.get("description"), "licence (gensim-data)": glove_info.get("license"),
        "md5 (gensim-data, checked on download)": glove_info.get("checksum"),
        "archive": str(archive.relative_to(ROOT)), "archive_sha256": sha256(archive),
        "native_format": str(kv_path.relative_to(ROOT)), "vocabulary": len(vectors.index_to_key),
        "dimensions": int(vectors.vector_size),
    }
    print(f"glove: {len(vectors.index_to_key):,} words x {vectors.vector_size} dimensions")

    manifest["written_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["python"] = sys.version.split()[0]
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"Manifest written: {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
