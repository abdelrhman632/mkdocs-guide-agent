"""Build and query two exact cosine indexes over the MkDocs guides and images."""
import io
import json
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from fastembed import ImageEmbedding, TextEmbedding
from PIL import Image

CACHE = Path(".cache")
TEXT = "sentence-transformers/all-MiniLM-L6-v2"
CLIP = "Qdrant/clip-ViT-B-32-"


def clean(line):
    if re.match(r"^\s*\[[^]]+\]:\s+", line):
        return ""
    line = re.sub(r"^\s*(?:!!!|\?\?\?\+?)\s+\S+\s*", "", line)
    line = re.sub(r"!?\[([^]]*)\](?:\([^)]*\)|\[[^]]*\])", r"\1", line)
    line = re.sub(r"</?[a-zA-Z][^>]*>", "", line)
    return " ".join(line.replace("`", "").replace("**", "").split())


def sections(text):
    headings, lines, fence = {}, [], None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence:
            if line.strip() == fence:
                fence = None
            else:
                lines.append(line)
        elif marker:
            fence = marker[1]
        elif h := re.match(r"^(#{1,6})\s+(.+)", line):
            if lines:
                yield " > ".join(headings.values()), lines
            level = len(h[1])
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = clean(h[2])
            lines = []
        elif line.strip() != "---":
            lines.append(clean(line))
    yield " > ".join(headings.values()), lines


def chunks(path, tokenizer):
    def size(s):
        return len(tokenizer.encode(s).ids)

    for title, lines in sections(path.read_text(encoding="utf8")):
        prefix = title + "\n"
        buf = ""
        for line in re.split(r"\n\s*\n", "\n".join(lines)):
            if not line.strip():
                continue
            line += "\n"
            candidate = buf + line + "\n"
            if size(prefix + candidate) > 240:
                if buf.strip():
                    yield dict(file=path.name, heading=title, text=buf.strip("\n"))
                buf = ""
                while size(prefix + line) > 240:
                    cut = tokenizer.encode(prefix + line).offsets[220][0] - len(prefix)
                    if cut <= 0:
                        raise ValueError(f"Heading too long in {path}")
                    yield dict(file=path.name, heading=title, text=line[:cut])
                    line = line[cut:]
            buf += line + "\n"
        if buf.strip():
            yield dict(file=path.name, heading=title, text=buf.strip("\n"))


@lru_cache
def encoder(name):
    return TextEmbedding(name, cache_dir=str(CACHE), threads=3)


def normalized(vectors):
    matrix = np.array(list(vectors), dtype="float32", order="C")
    faiss.normalize_L2(matrix)
    return matrix


def save(name, rows, vectors):
    data = normalized(vectors)
    index = faiss.IndexFlatIP(data.shape[1])
    index.add(data)
    assert index.ntotal == len(rows)
    faiss.write_index(index, str(CACHE / f"{name}.faiss"))
    (CACHE / f"{name}.json").write_text(json.dumps(rows), encoding="utf8")
    print(name, len(rows), data.shape[1], flush=True)


def build(root):
    import resvg_py
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    base = f"https://github.com/mkdocs/mkdocs/blob/{rev}/docs/"
    model = encoder(TEXT)
    guides = sorted((root / "docs/user-guide").glob("*.md"))
    rows = [row for path in guides for row in chunks(path, model.model.tokenizer)]
    for row in rows:
        row["url"] = base + "user-guide/" + row["file"]
    save("docs", rows, model.embed([r["heading"] + "\n" + r["text"] for r in rows], batch_size=16))
    images, metadata = [], []
    for path in sorted((root / "docs/img").iterdir()):
        if path.suffix == ".svg":
            source = io.BytesIO(resvg_py.svg_to_bytes(dpi=96, background="white", svg_string=path.read_text(encoding="utf8")))
        elif path.suffix in {".png", ".jpeg", ".jpg", ".webp"}:
            source = path
        else:
            continue
        with Image.open(source) as im:
            images.append(im.convert("RGB"))
        metadata.append(dict(file=path.name, url=base + "img/" + path.name))
    vision = ImageEmbedding(CLIP + "vision", cache_dir=str(CACHE), threads=3)
    save("images", metadata, vision.embed(images, batch_size=2))
    encoder(CLIP + "text")


@lru_cache
def load(name):
    return (faiss.read_index(str(CACHE / f"{name}.faiss")),
            json.loads((CACHE / f"{name}.json").read_text(encoding="utf8")))


def search(query, images=False, limit=3):
    index, rows = load("images" if images else "docs")
    model = encoder(CLIP + "text" if images else TEXT)
    scores, ids = index.search(normalized(model.embed([query])), min(limit, index.ntotal))
    return [dict(rows[i], cosine=round(float(s), 4)) for i, s in zip(ids[0], scores[0])]


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "mkdocs"))

