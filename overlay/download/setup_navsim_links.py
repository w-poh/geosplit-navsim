import sys
from pathlib import Path

dataset = Path(sys.argv[1]).resolve()
target = Path(sys.argv[2])
merged = "all_splits"
merged_splits = ["trainval", "test"]

assert (dataset / "navsim_logs").is_dir(), f"no navsim_logs in {dataset}"


def link(source, destination):
    destination.unlink(missing_ok=True)
    destination.symlink_to(source)


target.mkdir(parents=True, exist_ok=True)
for entry in dataset.iterdir():
    if entry.name in ["navsim_logs", "sensor_blobs"]:
        (target / entry.name / merged).mkdir(parents=True, exist_ok=True)
        seen = set()
        for split in entry.iterdir():
            link(split, target / entry.name / split.name)
            if split.name in merged_splits:
                for item in split.iterdir():
                    assert item.name not in seen, f"{item.name} is in more than one of {merged_splits}"
                    seen.add(item.name)
                    link(item, target / entry.name / merged / item.name)
    else:
        link(entry, target / entry.name)
