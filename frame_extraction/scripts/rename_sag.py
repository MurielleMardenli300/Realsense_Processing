"""
rename_nav_sag.py - rename sequence folders and their trigger .json files from
x_nav_sag_x to x_sag_nav_x (e.g. 2_nav_sag_reg -> 2_sag_nav_reg,
2_nav_sag_reg.trigger.json -> 2_sag_nav_reg.trigger.json).

    python rename_nav_sag.py /path/to/data              # dry run: only prints what would change
    python rename_nav_sag.py /path/to/data --apply      # does the renaming

Searches the given folder and all its sub-folders. Only folders and .json files
whose name contains "nav_sag" are renamed; the files inside a renamed folder keep
their names. A rename is skipped (and reported) if the new name already exists.
--fix_json_field also updates the "file" entry inside each trigger .json
(e.g. "data/11_14/raphael/2_nav_sag_reg.db3") so it matches the new name.
"""

import argparse
import json
import os

OLD, NEW = "sag_dyn", "sag_nav"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--apply", action="store_true", help="Rename for real (default: dry run)")
    ap.add_argument("--fix_json_field", action="store_true",
                    help='Also replace nav_sag by sag_nav in the "file" field inside the .json files')
    args = ap.parse_args()

    todo = []
    # bottom-up, so a folder is renamed after everything inside it
    for dirpath, dirnames, filenames in os.walk(args.root, topdown=False):
        for name in filenames:
            if name.lower().endswith(".json") and OLD in name:
                todo.append((os.path.join(dirpath, name), "json"))
        for name in dirnames:
            if OLD in name:
                todo.append((os.path.join(dirpath, name), "folder"))

    if not todo:
        print(f'Nothing named with "{OLD}" under {args.root}')
        return

    done = skipped = 0
    for path, kind in todo:
        parent, name = os.path.split(path)
        new_path = os.path.join(parent, name.replace(OLD, NEW))
        if os.path.exists(new_path):
            print(f"SKIP (exists)  {path}  ->  {new_path}")
            skipped += 1
            continue
        print(f"{'rename' if args.apply else 'would rename'} {kind:6s} {path}  ->  {os.path.basename(new_path)}")
        if not args.apply:
            continue
        if kind == "json" and args.fix_json_field:
            with open(path) as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("file"), str) and OLD in data["file"]:
                data["file"] = data["file"].replace(OLD, NEW)
                with open(path, "w") as fh:
                    json.dump(data, fh, indent=2)
        os.rename(path, new_path)
        done += 1

    if args.apply:
        print(f"\n{done} renamed, {skipped} skipped")
    else:
        print(f"\nDry run: {len(todo) - skipped} would be renamed, {skipped} skipped. Add --apply to do it.")


if __name__ == "__main__":
    main()