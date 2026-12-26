"""Compare the complete engine inputs without running a simulation."""

from argparse import ArgumentParser
from pathlib import Path

from model import build_model
from physicell import Model


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", action="store_true", help="also check both inputs with an installed backend"
    )
    args = parser.parse_args()

    python_model = build_model()
    yaml_model = Model.from_yaml(Path(__file__).with_name("model.yaml"))
    for model in (python_model, yaml_model):
        model.validate()
        if args.native:
            model.validate_native()

    payload = python_model.to_bytes()
    if payload != yaml_model.to_bytes():
        raise SystemExit("Python and YAML produce different engine inputs.")
    print(f"Identical engine inputs ({len(payload):,} bytes).")


if __name__ == "__main__":
    main()
