"""Optional ESM-2 protein language model embeddings. Needs torch and transformers."""
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from common import RESULTS, read_fasta

MODEL = "facebook/esm2_t6_8M_UR50D"
MAX_RESIDUES = 1022  # model limit


def main(model_name=MODEL):
    seqs = read_fasta(RESULTS / "all_proteins.fa")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    torch.set_grad_enabled(False)

    vectors, start = [], time.time()
    for n, (name, seq) in enumerate(seqs.items(), 1):
        tokens = tokenizer(seq[:MAX_RESIDUES], return_tensors="pt")
        hidden = model(**tokens).last_hidden_state[0]
        vectors.append(hidden[1:-1].mean(0).numpy())  # drop start and end tokens
        if n % 200 == 0 or n == len(seqs):
            print(f"{n}/{len(seqs)} proteins, {time.time() - start:.0f}s")

    X = np.vstack(vectors)
    np.savez_compressed(RESULTS / "features_esm2.npz", ids=np.array(list(seqs)), X=X,
                        columns=np.array([f"esm{i}" for i in range(X.shape[1])]))
    print("saved features_esm2.npz", X.shape)


if __name__ == "__main__":
    main(*sys.argv[1:])
