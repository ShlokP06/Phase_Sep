import torch
import esm

class ESMEmbedder:
    def __init__(self, model_name="esm2_t33_650M_UR50D", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.alphabet = esm.pretrained.__dict__[model_name]()
        self.model = self.model.eval().to(self.device)
        self.batch_converter = self.alphabet.get_batch_converter()
        # last layer index
        self.repr_layer = int(model_name.split("_t")[1].split("_")[0])

    def embed(self, sequence: str) -> torch.Tensor:
        return self.embed_batch([sequence])[0]

    def embed_batch(self, sequences: list) -> torch.Tensor:
        data = [("", seq) for seq in sequences]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)

        with torch.no_grad():
            results = self.model(tokens, repr_layers=[self.repr_layer], return_contacts=False)

        # (B, L, D) — slice off BOS/EOS tokens, then mean-pool
        reps = results["representations"][self.repr_layer]  # (B, L+2, D)
        embeddings = []
        for i, seq in enumerate(sequences):
            # tokens 1 .. len(seq) are residue tokens
            embeddings.append(reps[i, 1: len(seq) + 1].mean(0))

        return torch.stack(embeddings)  # (B, D)
