"""Prepare an independent wet-rice control for the frozen Round 2 D model."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from prepare import ROOT, build_plan, download_source, write_json
from run_material_holdouts import AUDIT

RETEST = AUDIT / "d_negative_retest"


def main():
    RETEST.mkdir(parents=True, exist_ok=True)
    (ROOT / "audio").mkdir(exist_ok=True)
    plan = [row for row in build_plan(("Wet Rice",), require_training_labels=False)
            if row["label"] == 0 and row["split"] == "test"]
    sources = defaultdict(list)
    for row in plan:
        sources[row["source_path"]].append(row)
    wet, errors = [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(download_source, rows): path for path, rows in sources.items()}
        for job in as_completed(jobs):
            try:
                wet.extend(job.result())
            except (OSError, RuntimeError, ValueError) as error:
                errors.append({"source_path": jobs[job], "error": str(error)})
    wet.sort(key=lambda row: (row["source_path"], row["source_frame"]))
    write_json(RETEST / "wet_rice_independent_manifest.json", {"clips": wet, "planned_windows": len(plan), "errors": errors})
    print(f"Wet-rice controls: {len(wet)}/{len(plan)} windows from {len(sources)} source files, {len(errors)} failed ranges", flush=True)


if __name__ == "__main__":
    main()
