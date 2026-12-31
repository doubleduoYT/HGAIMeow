import argparse
import json

from . import write

ap = argparse.ArgumentParser(description="HGSoft knowledge: shared facts, SFT candidates, held-out evaluation set")
ap.add_argument("--write", action="store_true")
a = ap.parse_args()
if a.write:
    print(json.dumps(write(), ensure_ascii=False, indent=1))
else:
    ap.print_help()
