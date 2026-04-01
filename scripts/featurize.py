"""Walk a directory of AF3 outputs and save .pt feature files."""
import argparse
from pathlib import Path
from src.features.af3_parser import extract_af3_features

def find_pairs(af3_dir: Path):
    for cif in sorted(af3_dir.rglob("*.cif")):
        stem = cif.stem
        json_candidates = [
            cif.parent / f"{stem}_confidences.json",
            cif.parent / f"{stem}_confidence_scores.json",
        ]
        for json_path in json_candidates:
            if json_path.exists():
                yield cif, json_path
                break

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("af3_dir", help="Directory containing AF3 output folders")
    parser.add_argument("out_dir", help="Directory to write .pt feature files")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    af3_dir = Path(args.af3_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = list(find_pairs(af3_dir))
    print(f"Found {len(pairs)} CIF/JSON pairs in {af3_dir}")

    for cif_path, json_path in pairs:
        out_path = out_dir / f"{cif_path.stem}_af3_features.pt"
        if out_path.exists() and not args.overwrite:
            print(f"  skip {cif_path.name} (already exists)")
            continue
        try:
            extract_af3_features(cif_path, json_path, save_path=out_path)
            print(f"  saved {out_path.name}")
        except Exception as e:
            print(f"  ERROR {cif_path.name}: {e}")


if __name__ == "__main__":
    main()
