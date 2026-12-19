from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m neuralquad",
        description=(
            "NeuralQuad extracts cross-field-aligned quad meshes from triangle meshes. "
            "It also owns field conversion between .vec and .rosy artifacts."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    extract = subparsers.add_parser(
        "extract-quad-mesh",
        help="Extract a quad mesh from a triangle mesh and field input.",
    )
    extract.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    train = subparsers.add_parser("train-crossfield", help="Train and validate a NeurCross field locally.")
    train.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)

    parser.epilog = (
        "High-level functionality:\n"
        "  extract-quad-mesh  Generate a quad mesh from .vec or .rosy input.\n\n"
        "  extract  Alias for extract-quad-mesh.\n\n"
        "Examples:\n"
        "  `python -m neuralquad --help`\n"
        "  `python -m neuralquad extract-quad-mesh --help`\n"
        "  `python -m neuralquad extract-quad-mesh mesh.ply field.rosy output.obj`"
    )
    return parser


def main() -> None:
    parser = build_parser()
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return

    command, command_args = argv[0], argv[1:]

    if command == "train-crossfield":
        from neuralquad.train_crossfield import main as train_main

        train_main(command_args)
        return

    if command == "extract-quad-mesh" or command == "extract":
        from neuralquad.extract_quad_mesh import extract_main

        sys.argv = ["neuralquad.extract_quad_mesh", *command_args]
        extract_main()
        return

    parser.error(f"unknown command: {command}")


if __name__ == "__main__":
    main()
