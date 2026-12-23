"""Install requirements first. SCREENER_RUNTIME_DIR selects the private asset root."""

import argparse
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.runtime_assets import install, prepare_nlp


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--matching-only", action="store_true", help="MPNet and NLP only")
    mode.add_argument(
        "--nlp-only",
        action="store_true",
        help="Check installed spaCy and prepare NLTK only",
    )
    mode.add_argument(
        "--fetch", action="store_true", help="Install the pinned Space pair and MPNet"
    )
    mode.add_argument(
        "--from-local", type=Path, help="Use a verified local pair instead of the Space"
    )
    mode.add_argument(
        "--verify", action="store_true", help="Offline integrity and prediction check"
    )
    parser.add_argument(
        "--weights", type=Path, help="Use a local copy of the pinned safetensors file"
    )
    args = parser.parse_args()
    if args.weights and not (args.fetch or args.from_local or args.matching_only):
        parser.error("--weights requires --fetch, --matching-only or --from-local")
    try:
        if args.matching_only:
            install(None, args.weights, matching_only=True)
            prepare_nlp(fetch=True)
            print("Verified MPNet and NLP. Classification unavailable.")
            return 0
        if args.nlp_only:
            prepare_nlp(fetch=True)
            print("Verified spaCy and NLTK.")
            return 0
        if not args.verify:
            install(args.from_local, args.weights)
            prepare_nlp(fetch=True)
        from utils.screener import _load_models

        runtime = _load_models()
        print(
            f"{runtime.directory.name}: verified SVC, {len(runtime.encoder.classes_)} labels, "
            f"{runtime.classifier.n_features_in_} features, prediction OK."
        )
    except requests.RequestException as exc:
        parser.exit(
            1,
            f"Public asset download failed ({type(exc).__name__}). Retry preparation.\n",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(
            1, f"Runtime unavailable: {exc}. Check requirements and run --fetch.\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
