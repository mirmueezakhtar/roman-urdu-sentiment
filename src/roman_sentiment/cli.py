import argparse
import csv
import json
import sys

from . import __version__
from .model import SentimentModel, cross_validate, default_model, load_csv


def get_model(path):
    return SentimentModel.load(path) if path else default_model()


def cmd_predict(args):
    model = get_model(args.model)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    for t in texts:
        r = model.analyze(t)
        if args.json:
            print(json.dumps(r, ensure_ascii=False))
            continue
        print(f"{r['label']:<4} {r['confidence']:>5.0%}  {t}")
        if args.explain:
            words = sorted(r["word_scores"], key=lambda x: -abs(x[1]))[:6]
            for w, s in words:
                print(f"           {'+' if s > 0 else '-'} {w} ({s:+.2f})")
            if r["unknown_ratio"] > 0.6:
                print("           (most words are new to the model, so this is a weak guess)")


def cmd_batch(args):
    model = get_model(args.model)
    with open(args.input, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if args.column not in (reader.fieldnames or []):
            sys.exit(f"column '{args.column}' not found. columns are: {reader.fieldnames}")
        rows = list(reader)
        fields = reader.fieldnames + ["sentiment", "confidence"]

    out = open(args.output, "w", encoding="utf-8", newline="") if args.output else sys.stdout
    w = csv.DictWriter(out, fieldnames=fields)
    w.writeheader()
    counts = {}
    for row in rows:
        proba = model.predict_proba(row[args.column] or "")
        label = max(proba, key=proba.get)
        row["sentiment"], row["confidence"] = label, f"{proba[label]:.3f}"
        counts[label] = counts.get(label, 0) + 1
        w.writerow(row)
    if args.output:
        out.close()
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        print(f"wrote {len(rows)} rows to {args.output} ({summary})", file=sys.stderr)


def cmd_eval(args):
    texts, labels = load_csv(args.data) if args.data else load_csv()
    r = cross_validate(texts, labels, k=args.folds)
    print(f"sentences: {len(texts)}   {args.folds}-fold cross validation")
    print(f"accuracy: {r['accuracy']:.1%}\n")
    print(f"{'label':<8}{'precision':>10}{'recall':>8}{'f1':>6}")
    for c, m in r["per_class"].items():
        print(f"{c:<8}{m['precision']:>10.2f}{m['recall']:>8.2f}{m['f1']:>6.2f}")
    classes = list(r["per_class"])
    print("\nconfusion (rows = actual, cols = predicted)")
    print(" " * 8 + "".join(f"{c:>6}" for c in classes))
    for a in classes:
        print(f"{a:<8}" + "".join(f"{r['confusion'][a].get(p, 0):>6}" for p in classes))
    if args.mistakes:
        print("\nmistakes:")
        for t, y, p in r["mistakes"]:
            print(f"  [{y} -> {p}] {t}")


def cmd_train(args):
    texts, labels = load_csv(args.data, args.text_col, args.label_col)
    model = SentimentModel(bigrams=not args.no_bigrams).fit(texts, labels)
    model.save(args.output)
    print(f"trained on {len(texts)} rows, labels {model.classes}, vocab {len(model.vocab)} -> {args.output}")


def cmd_serve(args):
    from .server import run
    run(get_model(args.model), args.host, args.port)


def build_parser():
    p = argparse.ArgumentParser(prog="roman-sentiment",
                                description="Sentiment analysis for Roman Urdu text.")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("predict", help="classify sentences (args or stdin, one per line)")
    s.add_argument("text", nargs="*")
    s.add_argument("-e", "--explain", action="store_true", help="show which words decided it")
    s.add_argument("--json", action="store_true")
    s.add_argument("-m", "--model", help="model.json from 'train' (default: built-in)")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("batch", help="add a sentiment column to a CSV file")
    s.add_argument("input")
    s.add_argument("-c", "--column", default="text", help="column with the text (default: text)")
    s.add_argument("-o", "--output", help="output CSV (default: print)")
    s.add_argument("-m", "--model")
    s.set_defaults(func=cmd_batch)

    s = sub.add_parser("eval", help="cross-validate on the built-in data or your CSV")
    s.add_argument("--data", help="CSV with text,label columns")
    s.add_argument("-k", "--folds", type=int, default=5)
    s.add_argument("--mistakes", action="store_true")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("train", help="train on your own labeled CSV")
    s.add_argument("data")
    s.add_argument("-o", "--output", default="model.json")
    s.add_argument("--text-col", default="text")
    s.add_argument("--label-col", default="label")
    s.add_argument("--no-bigrams", action="store_true")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("serve", help="web page + JSON API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("-p", "--port", type=int, default=8000)
    s.add_argument("-m", "--model")
    s.set_defaults(func=cmd_serve)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
