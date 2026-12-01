"""Train EEG-X and prepare datasets."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train or evaluate a YAML configuration")
    train.add_argument("--config", required=True, help="EEG-X YAML configuration")
    from eegx.data.prepare import configure_parser

    prepare = commands.add_parser("prepare", help="Prepare native EEG recordings")
    configure_parser(prepare)
    split = commands.add_parser("split", help="Create a fixed-split dataset release")
    split.add_argument("--source", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--protocol", required=True)
    args = parser.parse_args()
    if args.command == "train":
        from eegx.runner import run_config

        print(run_config(args.config))
    elif args.command == "prepare":
        from eegx.data.prepare import run_command

        run_command(args, prepare)
    else:
        from eegx.data.release.build import build_release

        manifest = build_release(args.source, args.output, args.protocol)
        print(json.dumps({"status": "ready", "datasets": len(manifest["datasets"])}))


if __name__ == "__main__":
    main()
