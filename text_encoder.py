import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight']
        self.position = weights['positional_embedding']
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']

    def embed(self, tokens):
        words = self.embedding[tokens]

        return words + self.position

    def __call__(self, tokens):
        # TODO-07
        x = self.embed(tokens)

        for block in self.blocks:
            x = block(x, causal=True)

        x = self.post_norm(x)

        eot = 49407
        positions = []
        for row in tokens:
            positions.append(int(np.argmax(row == eot)))
        positions = np.array(positions, dtype='int64')

        pooled = np.stack([x[index, positions[index]] for index in range(x.shape[0])])

        output = pooled @ self.projection

        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        lengths[lengths < 1e-12] = 1e-12

        return output / lengths
