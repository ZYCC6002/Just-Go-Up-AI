import argparse

import numpy as np
from _workflow_config import PROJECT_ROOT, parse_workflow_args

from data_analysis.style_analysis import (
    _filter_desc,
    cluster_stats,
    compute_pc_analysis,
    compute_ridge_probe,
    extract_features,
    filter_by_grade_angle,
    load_cache,
    make_figure,
    parallel_analysis,
    print_cluster_report,
    project_2d,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VAE cluster style analysis."
    )
    parser.add_argument("--cluster-cache-path", type=str,
                        default=str(PROJECT_ROOT / "data/routes_clustered.pt"))
    parser.add_argument("--output-path", type=str,
                        default=str(PROJECT_ROOT / "data/style_analysis.png"))
    parser.add_argument("--max-routes", type=int, default=None)
    parser.add_argument("--min-grade", type=float, default=None,
                        help="Keep routes with floor(grade) >= this (e.g. 22 for V6).")
    parser.add_argument("--max-grade", type=float, default=None,
                        help="Keep routes with floor(grade) <= this (e.g. 22 for V6).")
    parser.add_argument("--min-angle", type=float, default=None)
    parser.add_argument("--max-angle", type=float, default=None)
    parser.add_argument("--no-grade-panel", action="store_true",
                        help="Omit the grade distribution panel (useful for micro-clusters "
                             "where grade has no variance).")
    parser.add_argument("--no-umap", action="store_true",
                        help="Use PCA for 2D scatter instead of UMAP.")
    parser.add_argument("--umap-n-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--n-permutations", type=int, default=200,
                        help="Number of permutations for parallel analysis (default 200).")
    parser.add_argument("--seed", type=int, default=42)
    args = parse_workflow_args(parser, "style")

    print(f"Loading cache: {args.cluster_cache_path}")
    samples, latent_matrix, cluster_ids, payload = load_cache(args.cluster_cache_path)

    if args.max_routes is not None:
        samples       = samples[:args.max_routes]
        latent_matrix = latent_matrix[:args.max_routes]
        cluster_ids   = cluster_ids[:args.max_routes]

    any_filter = any(x is not None for x in [
        args.min_grade, args.max_grade, args.min_angle, args.max_angle,
    ])
    if any_filter:
        samples, latent_matrix, cluster_ids, n_filtered = filter_by_grade_angle(
            samples, latent_matrix, cluster_ids,
            min_grade=args.min_grade, max_grade=args.max_grade,
            min_angle=args.min_angle, max_angle=args.max_angle,
        )
        if n_filtered:
            print(f"  Filtered out {n_filtered} routes by grade/angle → {len(samples)} remaining")
        if not samples:
            raise SystemExit("No routes remain after grade/angle filter.")

    print(f"  {len(samples)} routes, {latent_matrix.shape[1]}D latent space")
    unique, counts = np.unique(cluster_ids, return_counts=True)
    for u, c in zip(unique.tolist(), counts.tolist()):
        print(f"  {'noise' if u == -1 else f'cluster {u}'}: {c}")

    print("Extracting interpretable features...")
    features = extract_features(samples)

    print(f"Running parallel analysis ({args.n_permutations} permutations)...")
    real_ev, real_evr, noise_p95_ev, n_genuine = parallel_analysis(
        latent_matrix, n_permutations=args.n_permutations, seed=args.seed,
    )
    # Convert noise p95 eigenvalues to explained-variance-ratio scale for plotting
    total_var = real_ev.sum()
    noise_p95_evr = noise_p95_ev / total_var if total_var > 0 else noise_p95_ev
    print(f"  Genuine style PCs (p95): {n_genuine} of {latent_matrix.shape[1]}")

    print("Computing PC feature correlations (all PCs >5% variance)...")
    # Compute all PCs so we can filter by the >5% threshold in the plot/report
    n_pcs_to_compute = min(latent_matrix.shape[1], latent_matrix.shape[0] - 1)
    pc_scores, pc_ev_ratio, pc_cors = compute_pc_analysis(
        latent_matrix, features, n_pcs=n_pcs_to_compute,
    )

    print("Computing cluster statistics...")
    stats = cluster_stats(features, cluster_ids)

    print("Running Ridge R² probes...")
    ridge_results = compute_ridge_probe(latent_matrix, samples, features)
    grade_r2 = ridge_results.get("grade_r2")
    angle_r2 = ridge_results.get("angle_r2")
    print(f"  Grade R²: {f'{grade_r2:.4f}' if grade_r2 is not None else 'N/A (no grade variance)'}")
    print(f"  Angle R²: {f'{angle_r2:.4f}' if angle_r2 is not None else 'N/A (no angle variance)'}")

    n_noise = int((cluster_ids == -1).sum())
    print_cluster_report(
        stats, ridge_results,
        n_genuine, n_noise, pc_cors, pc_ev_ratio=pc_ev_ratio,
    )

    print("Computing 2D projection for scatter...")
    projected_2d, proj_label = project_2d(
        latent_matrix,
        use_umap=not args.no_umap,
        n_neighbors=args.umap_n_neighbors,
        min_dist=args.umap_min_dist,
        seed=args.seed,
    )

    method = payload.get("method", "kmeans")
    fdesc  = _filter_desc(args.min_grade, args.max_grade, args.min_angle, args.max_angle)
    title_suffix = f"  —  {method.upper()}, {len(stats)} clusters  |  {fdesc}"

    print("Generating figure...")
    make_figure(
        projected_2d, proj_label,
        pc_scores, pc_ev_ratio,
        real_evr, noise_p95_evr, n_genuine,
        features, cluster_ids, stats,
        ridge_results,
        latent_dim=latent_matrix.shape[1],
        method=method,
        title_suffix=title_suffix,
        show_grade_panel=not args.no_grade_panel,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
