"""Validate published step boundaries and their chain of input hashes."""
from pathlib import Path
import argparse

from jsonschema import Draft202012Validator
from try4_pixels import read, sha

SCHEMA = read(Path(__file__).resolve().parents[1]/"src/schemas/try4.schema.json")
Draft202012Validator.check_schema(SCHEMA)
validator = Draft202012Validator(SCHEMA)


def run(out,through):
    names = ["image_transforms","camera_calibration","plane_candidates","segmentation_evidence"]
    for i,name in enumerate(names[:through]):
        data = read(out/(name+".json"))
        validator.validate(data)
        if i:
            source = 0 if i==3 else i-1
            key = ["","transforms_hash","calibration_hash","input_hash"][i]
            if data[key]!=sha(out/(names[source]+".json")):
                raise ValueError("Mismatched provenance")
        if i==0:
            photos = [r["name"] for r in data["images"]]
            if len(set(photos))!=len(photos):
                raise ValueError("Duplicate input")
        if i==1:
            if photos!=[r["name"] for r in data["cameras"]]:
                raise ValueError("Camera identity mismatch")
            connected = [r["name"] for r in data["cameras"] if r["connected"]]
        if i==2 and connected!=data["names"]:
            raise ValueError("Unsupported camera in planes")
        if i==3:
            if photos!=[r["name"] for r in data["images"]]:
                raise ValueError("Incomplete segmentation")
            for layer,digest in data["artifacts"].items():
                if sha(out/(layer+".json"))!=digest:
                    raise ValueError("Model output changed")
        if data["decision"]!=("review_required" if i==3 else "proceed"):
            raise ValueError(f"Gate failed for {name}")
        print(name,"valid",data["decision"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room",type=Path)
    parser.add_argument("--through",type=int,choices=range(1,5),default=4)
    args = parser.parse_args()
    run(args.room/"output_try4",args.through)
