import argparse
from pathlib import Path

from app.schemas.language import LanguageRequest
from app.services.language_embedding import embed_image
from app.services.language_store import LanguageStore


def main():
    parser = argparse.ArgumentParser(description="Build or query a language-labelled symbol index")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("embed").add_argument("image_path")
    train = commands.add_parser("train")
    train.add_argument("--neighbours", type=int, default=5)
    selection = train.add_mutually_exclusive_group(required=True)
    selection.add_argument("--train-ids", type=Path, help="Reviewed training symbol IDs, one per line")
    selection.add_argument("--all-labelled", action="store_true", help="Use all labelled symbols in a development database")
    predict = commands.add_parser("predict")
    predict.add_argument("image_path")
    predict.add_argument("--top-k", type=int, default=3)
    predict.add_argument("--symbol-id", type=int)
    args = parser.parse_args()
    try:
        if args.command == "embed":
            vector = embed_image(args.image_path)
            print(f"shape={vector.shape} values={vector[:8].tolist()}")
        elif args.command == "train":
            train_ids = None
            if args.train_ids:
                train_ids = [int(line) for line in args.train_ids.read_text(encoding="utf-8").splitlines()]
            model = LanguageStore.configured().train(args.neighbours, train_ids)
            print(model.metadata.model_dump_json(indent=2))
        else:
            request = LanguageRequest(image_path=args.image_path, top_k=args.top_k, symbol_id=args.symbol_id)
            print(LanguageStore.configured().load().predict(request).model_dump_json(indent=2))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
