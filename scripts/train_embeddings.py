import argparse
from pathlib import Path
import multiprocessing
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

def read_corpus(corpus_path: Path):
    sentences = []
    with corpus_path.open("r", encoding="utf8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                sentences.append(s)
    return sentences

def tokenize(sentences):
    return [simple_preprocess(s) for s in sentences]

def train_save(tokenized_sentences, out_dir: Path, args):
    workers = max(1, multiprocessing.cpu_count() - 1)
    model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=args.size,
        window=args.window,
        min_count=args.min_count,
        workers=workers,
        sg=1 if args.sg else 0,
        negative=args.negative,
        epochs=args.epochs,
        seed=args.seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file = out_dir / "word2vec_gensim.model"
    kv_file = out_dir / "word_vectors.kv"

    model.save(str(model_file))
    model.wv.save(str(kv_file))

    return model, model.wv, model_file, kv_file

def build_parser():
    p = argparse.ArgumentParser(description="Train Word2Vec (gensim) from a corpus file.")
    p.add_argument("--corpus", type=str, required=True, help="Path to corpus (one sentence per line).")
    p.add_argument("--out", type=str, default="models", help="Directory to save model & vectors.")
    p.add_argument("--size", type=int, default=100, help="Embedding dimension.")
    p.add_argument("--window", type=int, default=5, help="Context window size.")
    p.add_argument("--min-count", type=int, default=2, help="Min frequency to include token in vocab.")
    p.add_argument("--epochs", type=int, default=10, help="Number of epochs.")
    p.add_argument("--negative", type=int, default=10, help="Negative samples (for skip-gram).")
    p.add_argument("--sg", action="store_true", help="Use skip-gram. Default is CBOW.")
    p.add_argument("--seed", type=int, default=42)
    return p

def main():
    parser = build_parser()
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        raise SystemExit(f"Corpus file not found: {corpus_path}")
    out_dir = Path(args.out)

    print("Reading Corpus...")
    sentences = read_corpus(corpus_path)
    print(f" -> Read {len(sentences)} sentences")

    print("Tokenizing...")
    tokenized = tokenize(sentences)
    print(f" -> Tokenized into {len(tokenized)} sentence lists")

    print("Training Word2Vec (gensim). This may take a while for a large corpora...")
    model, kv, model_file, kv_file = train_save(tokenized, out_dir, args)
    print(f"Saved full model: {model_file}")
    print(f"Saved Keyed vectors: {kv_file}")

    demo_words = ["king", "queen", "nlp", "learning"]
    for w in demo_words:
        if w in kv:
            sims = kv.most_similar(w, topn=5)
            print(f"\nNearest to '{w}': {sims}")
        else:
            print(f"\nWord '{w}' not in vocab (maybe rare or not in corpus).")

if __name__ == "__main__":
    main()