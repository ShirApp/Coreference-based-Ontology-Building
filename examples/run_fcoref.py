"""Run fastcoref on documents and write the input file for create_clean_nodes.py:
one coreference chain per line, mentions separated by TAB.

Input: a JSON list of {"text": ...} objects (as written by fetch_pubmed.py),
or a plain .txt file with one document per line.

Example:
    python examples/run_fcoref.py --input abstracts.json --out chains.tsv
"""
import argparse, json, time
import torch
from fastcoref import FCoref

def load_texts(path):
    if path.endswith(".json"):
        return [d["text"] for d in json.load(open(path))]
    return [line.strip() for line in open(path, encoding="utf8") if line.strip()]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="chains.tsv")
    ap.add_argument("--batch", type=int, default=100)
    args = ap.parse_args()

    texts = load_texts(args.input)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = FCoref(device=device)
    start, n_chains = time.time(), 0
    with open(args.out, "w", encoding="utf8") as out:
        for i in range(0, len(texts), args.batch):
            for pred in model.predict(texts=texts[i:i + args.batch]):
                for cluster in pred.get_clusters(as_strings=True):
                    mentions = [" ".join(m.split()) for m in cluster]  # drop tabs/newlines inside mentions
                    if len(mentions) > 1:
                        out.write("\t".join(mentions) + "\n")
                        n_chains += 1
            print(f"{min(i + args.batch, len(texts))}/{len(texts)} docs, {n_chains} chains, {time.time() - start:.0f}s")
    print(f"wrote {n_chains} chains to {args.out} (device: {device})")
