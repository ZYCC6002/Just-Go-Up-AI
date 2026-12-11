import argparse

from _workflow_config import PROJECT_ROOT, parse_workflow_args

from data_analysis.routes_cluster import run_analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cluster CVAE latent vectors (KMeans or HDBSCAN) with optional pre-reduction."
    )
    # Data / model paths
    parser.add_argument("--db-path", type=str, default=str(PROJECT_ROOT / "data/raw/kilter_database.sqlite"))
    parser.add_argument("--cache-path", type=str, default=str(PROJECT_ROOT / "data/preprocessed_routes_cache.pt"))
    parser.add_argument("--checkpoint-path", type=str, default=str(PROJECT_ROOT / "data/route_cvae.pt"))
    parser.add_argument("--cluster-cache-path", type=str, default=str(PROJECT_ROOT / "data/routes_clustered.pt"))
    parser.add_argument("--metadata-source", type=str, default="kilter_board_csv")
    parser.add_argument("--metadata-product-id", type=int, default=1)
    parser.add_argument(
        "--onnx-path",
        type=str,
        default=None,
        help="Path to exported encoder ONNX file (route_cvae_encoder.onnx). "
             "When supplied, uses ONNX Runtime for latent extraction instead of loading "
             "the full PyTorch checkpoint. The .onnx.data sidecar file (if present) must "
             "be in the same directory. --checkpoint-path is still used to load vocabs.",
    )

    # Filtering
    parser.add_argument("--max-routes", type=int, default=5000)
    parser.add_argument("--min-grade", type=float, default=None)
    parser.add_argument("--max-grade", type=float, default=None)
    parser.add_argument("--min-angle", type=float, default=None)
    parser.add_argument("--max-angle", type=float, default=None)
    parser.add_argument("--include-ungraded", action="store_true")

    # Model
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    # Clustering method
    parser.add_argument("--method", type=str, choices=["kmeans", "hdbscan"], default="kmeans")

    # KMeans args
    parser.add_argument("--n-clusters", type=int, default=6, help="Number of clusters (KMeans only).")

    # HDBSCAN args
    parser.add_argument("--hdbscan-min-cluster-size", type=int, default=200, help="HDBSCAN min_cluster_size. With ~5000 routes, 200 typically yields 5-15 meaningful clusters. Lower values (e.g. 50) produce many micro-clusters.")
    parser.add_argument("--hdbscan-min-samples", type=int, default=15, help="HDBSCAN min_samples: number of neighbours required for a point to be a core point. Defaults to 15 — much lower than min_cluster_size so arc tails are not labelled as noise. Setting this equal to min_cluster_size (sklearn default) greatly increases noise points on sparse manifolds.")
    parser.add_argument("--no-noise", action="store_true", help="Reassign HDBSCAN noise points (label=-1) to the nearest cluster centroid. Eliminates noise from the cache entirely.")

    # Pre-reduction
    parser.add_argument("--pre-reduce", action="store_true", help="Apply dimensionality reduction before clustering.")
    parser.add_argument("--pre-reduce-method", type=str, choices=["pca", "umap"], default="umap")
    parser.add_argument("--pre-reduce-dims", type=int, default=5)
    parser.add_argument(
        "--umap-n-neighbors", type=int, default=50,
        help="UMAP n_neighbors for pre-reduction. Higher = more global structure preserved. "
             "15 creates a 70x density range on 5000 routes (local micro-clusters, bad for HDBSCAN). "
             "50 (1%% of dataset) gives smooth manifold structure. Default: 50.",
    )
    parser.add_argument(
        "--umap-min-dist", type=float, default=0.0,
        help="UMAP min_dist for pre-reduction. 0.0 packs similar points tightly, "
             "improving HDBSCAN density estimation. Default: 0.0.",
    )

    args = parse_workflow_args(parser, "cluster")

    run_analysis(
        db_path=args.db_path,
        cache_path=args.cache_path,
        checkpoint_path=args.checkpoint_path,
        cluster_cache_path=args.cluster_cache_path,
        metadata_source=args.metadata_source,
        metadata_product_id=args.metadata_product_id,
        max_routes=args.max_routes,
        method=args.method,
        n_clusters=args.n_clusters,
        hdbscan_min_cluster_size=args.hdbscan_min_cluster_size,
        hdbscan_min_samples=args.hdbscan_min_samples,
        pre_reduce=args.pre_reduce,
        pre_reduce_method=args.pre_reduce_method,
        pre_reduce_dims=args.pre_reduce_dims,
        umap_n_neighbors=args.umap_n_neighbors,
        umap_min_dist=args.umap_min_dist,
        batch_size=args.batch_size,
        latent_dim_override=args.latent_dim,
        min_grade=args.min_grade,
        max_grade=args.max_grade,
        min_angle=args.min_angle,
        max_angle=args.max_angle,
        include_ungraded=args.include_ungraded,
        seed=args.seed,
        no_noise=args.no_noise,
        onnx_path=args.onnx_path,
    )


if __name__ == "__main__":
    main()
