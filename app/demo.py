"""CLI demo:  python -m app.demo path/to/charge_sheet.pdf"""
import sys

from .pipeline.orchestrator import extract

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m app.demo <charge_sheet.pdf>")
    case = extract(sys.argv[1])
    print(case.model_dump_json(indent=2, exclude={"narrative_blocks"}))
    print("\n-- fields needing human review --")
    for path in case.fields_needing_review():
        print(" *", path)
