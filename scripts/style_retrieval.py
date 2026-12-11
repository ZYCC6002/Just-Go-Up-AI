"""Find similar Kilter Board routes from interpretable features in SQLite."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from _workflow_config import PROJECT_ROOT, parse_workflow_args

from data_analysis.style_retrieval import FEATURE_GROUPS, StyleRetriever
from data_preprocessing.route_preprocessing import build_training_samples_from_db


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=PROJECT_ROOT / "data/raw/kilter_database.sqlite")
    parser.add_argument("--angle", type=float, default=40)
    parser.add_argument("--grade-band", type=int, default=22, help="Raw BoardLib grade band (22 = V6).")
    parser.add_argument("--climb-name", action="append", help="Exact name or unambiguous substring.")
    parser.add_argument("--num-random-queries", type=int, default=5)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hold-count-weight", type=float, default=0.25)
    parser.add_argument("--output-path", type=Path, help="Optional CSV of ranked neighbors.")
    args = parse_workflow_args(parser, "style-retrieval")

    if args.k < 1 or args.num_random_queries < 1:
        parser.error("k and num_random_queries must be positive.")
    if not math.isfinite(args.hold_count_weight) or args.hold_count_weight < 0:
        parser.error("hold_count_weight must be finite and nonnegative.")
    if not args.db_path.is_file():
        parser.error(f"Database does not exist: {args.db_path}")

    if args.output_path and args.output_path.exists() and args.output_path.samefile(args.db_path):
        parser.error("The CSV output path points to the input database.")

    print(f"Loading routes from {args.db_path}", flush=True)
    all_samples, _ = build_training_samples_from_db(str(args.db_path))
    samples = [
        sample for sample in all_samples
        if args.angle in sample.angle_grades
        and math.floor(sample.angle_grades[args.angle]) == args.grade_band
    ]
    if len(samples) < 2:
        parser.error("Fewer than two routes match the angle and grade band.")
    retriever = StyleRetriever(samples, hold_count_weight=args.hold_count_weight)
    unique_indices = retriever.unique_indices
    if len(unique_indices) < 2:
        parser.error("The cohort has fewer than two distinct hold layouts.")
    print(
        f"{len(samples)} routes, {len(unique_indices)} distinct hold layouts "
        f"at {args.angle:g}°, grade band {args.grade_band}"
    )
    print(f"Mean hold metadata coverage: {np.mean([s.metadata_coverage for s in samples]):.1%}")

    queries = []
    for name in args.climb_name or []:
        key = name.casefold()
        matches = [i for i, sample in enumerate(samples) if key in sample.name.casefold()]
        exact = [i for i in matches if samples[i].name.casefold() == key]
        matches = exact or matches
        if len(matches) != 1:
            parser.error(f"{name!r} matched {len(matches)} routes in this cohort.")
        queries.append(matches[0])
    if not queries:
        rng = np.random.default_rng(args.seed)
        queries = rng.choice(
            unique_indices, size=min(args.num_random_queries, len(unique_indices)), replace=False
        ).tolist()

    rows = []
    for index in queries:
        query = samples[index]
        print(f"\n{query.name} ({query.num_holds} holds)")
        for rank, (neighbor_index, distance, contributions) in enumerate(
            retriever.neighbors(index, args.k), start=1
        ):
            neighbor = samples[neighbor_index]
            breakdown = ", ".join(
                f"{group}={value:.3f}" for group, value in zip(FEATURE_GROUPS, contributions, strict=True)
            )
            print(f"  {rank}. {neighbor.name} ({neighbor.num_holds} holds)  {distance:.3f}  [{breakdown}]")
            rows.append([
                query.uuid, query.name, query.num_holds, rank, neighbor.uuid, neighbor.name,
                neighbor.num_holds, args.angle, query.angle_grades[args.angle],
                neighbor.angle_grades[args.angle], distance, *contributions,
            ])

    if args.output_path:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        with args.output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "query_uuid", "query_name", "query_holds", "rank", "neighbor_uuid",
                "neighbor_name", "neighbor_holds", "angle", "query_grade",
                "neighbor_grade", "distance", *FEATURE_GROUPS,
            ])
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} neighbors to {args.output_path}")


if __name__ == "__main__":
    main()
