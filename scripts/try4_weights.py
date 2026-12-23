"""Fetch only the pinned public weights and processor files. No photo access."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import time

ROOT = Path(__file__).resolve().parents[1]/".try4-models"
MODELS = {
    "semantic": ("openmmlab/upernet-convnext-tiny","876ffc56b819a829448f7e81e9f8606deef6fb65"),
    "detector": ("IDEA-Research/grounding-dino-tiny","a2bb814dd30d776dcf7e30523b00659f4f141c71"),
    "mask": ("facebook/sam2.1-hiera-tiny","de431c4043854a71d8101e17995dfe596bf101a5")
}


def fetch(key):
    name,rev = MODELS[key]
    dest = ROOT/rev
    dest.mkdir(parents=True,exist_ok=True)
    with urlopen(f"https://huggingface.co/api/models/{name}/revision/{rev}?blobs=true", timeout=45) as r:
        info = json.load(r)
    if info["sha"]!=rev:
        raise ValueError("Revision mismatch")
    for entry in info["siblings"]:
        file = entry["rfilename"]
        if Path(file).name!=file or not file.endswith((".json",".txt",".safetensors")):
            continue
        path = dest/file
        def valid(p):
            if not p.exists() or p.stat().st_size!=entry["size"]:
                return False
            with p.open("rb") as stream:
                if "lfs" in entry:
                    return hashlib.file_digest(stream,"sha256").hexdigest()==entry["lfs"]["sha256"]
                h = hashlib.sha1(f"blob {entry['size']}\0".encode())
                h.update(stream.read())
                return h.hexdigest()==entry["blobId"]
        if valid(path):
            continue
        print(key,file,entry["size"],flush=True)
        temp = path.with_suffix(".part")
        for attempt in range(3):
            try:
                with urlopen(f"https://huggingface.co/{name}/resolve/{rev}/{file}",timeout=90) as src, temp.open("wb") as f:
                    while chunk:=src.read(1024**2):
                        f.write(chunk)
                if not valid(temp):
                    raise ValueError("Invalid download")
                temp.replace(path)
                break
            except (OSError,ValueError):
                if attempt==2:
                    raise
                time.sleep(2)
    print(key,"verified",flush=True)


if __name__=="__main__":
    for key in MODELS:
        fetch(key)
