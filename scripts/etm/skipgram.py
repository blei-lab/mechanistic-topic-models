"""
Script to train the skipgram model for the Embedded Topic Model.
This is from https://github.com/ahoho/ETM, with small changes to support jsonl files and gensim 4.0.
"""

import argparse
import json

import gensim
from tqdm import tqdm

parser = argparse.ArgumentParser(description="Skipgrams for The Embedded Topic Model")


class EpochLogger(gensim.models.callbacks.CallbackAny2Vec):
    """Callback to log training progress using a tqdm progress bar."""

    def __init__(self, total_epochs):
        self.epoch = 0
        self.total_epochs = total_epochs
        self.pbar = tqdm(total=total_epochs, desc="Training skipgram")

    def on_epoch_end(self, model):
        self.epoch += 1
        self.pbar.update(1)

    def on_train_end(self, model):
        self.pbar.close()


# Class for a memory-friendly iterator over the dataset
class MySentences(object):
    def __init__(self, filename, is_jsonl=False):
        self.filename = filename
        self.is_jsonl = is_jsonl

    def __iter__(self):
        with open(self.filename) as infile:
            for line in infile:
                if self.is_jsonl:
                    line = json.loads(line)["tokenized_text"]

                yield line.split()


### data and file related arguments
if __name__ == "__main__":
    parser.add_argument(
        "--data_file", type=str, default="", help="a .txt file containing the corpus"
    )
    parser.add_argument(
        "--is_jsonl", action="store_true", help="if the data file is in jsonl format"
    )
    parser.add_argument(
        "--vocab_file",
        type=str,
        default="",
        help="a .json vocab file for the data post processing, in order to save embeddings only for the words needed",
    )
    parser.add_argument(
        "--emb_file",
        type=str,
        default="embeddings.txt",
        help="file to save the word embeddings",
    )
    parser.add_argument(
        "--dim_rho", type=int, default=300, help="dimensionality of the word embeddings"
    )
    parser.add_argument(
        "--min_count",
        type=int,
        default=2,
        help="minimum term frequency (to define the vocabulary)",
    )
    parser.add_argument("--sg", type=int, default=1, help="whether to use skip-gram")
    parser.add_argument("--workers", type=int, default=25, help="number of CPU cores")
    parser.add_argument(
        "--negative_samples", type=int, default=10, help="number of negative samples"
    )
    parser.add_argument(
        "--window_size", type=int, default=4, help="window size to determine context"
    )
    parser.add_argument("--iters", type=int, default=50, help="number of iterations")

    args = parser.parse_args()

    # Gensim code to obtain the embeddings
    sentences = MySentences(args.data_file, args.is_jsonl)  # a memory-friendly iterator
    epoch_logger = EpochLogger(args.iters)

    model = gensim.models.Word2Vec(
        sentences,
        min_count=args.min_count,
        sg=args.sg,
        vector_size=args.dim_rho,
        epochs=args.iters,
        workers=args.workers,
        negative=args.negative_samples,
        window=args.window_size,
        callbacks=[epoch_logger],
    )
    # model.save(args.emb_file)

    vocab = list(json.load(open(args.vocab_file)).keys())
    # Write the embeddings to a file
    model_vocab = list(model.wv.key_to_index.keys())
    del sentences
    n = 0
    f = open(args.emb_file, "w")

    for v in tqdm(model_vocab, desc="Saving embeddings"):
        if v in vocab:
            vec = list(model.wv[v])
            f.write(v + " ")
            vec_str = ["%.9f" % val for val in vec]
            vec_str = " ".join(vec_str)
            f.write(vec_str + "\n")
            n += 1
    f.close()

    print("DONE! - saved embeddings for " + str(n) + " words.")
