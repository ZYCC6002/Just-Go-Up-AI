import argparse

from _workflow_config import parse_workflow_args

from route_visualizer import visualize_route


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a Kilter climb route on board image layers.")
    parser.add_argument("--climb-name", type=str, default="Alberts dream", help="Exact climb name to visualize.")
    args = parse_workflow_args(parser, "plot-route")
    visualize_route(args.climb_name)


if __name__ == "__main__":
    main()
