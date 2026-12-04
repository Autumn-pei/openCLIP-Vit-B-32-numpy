import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        mean = x.mean(axis=-1, keepdims=True)

        centered = x - mean

        variance = (centered * centered).mean(axis=-1, keepdims=True)

        normalized = centered / np.sqrt(variance + 1e-5)

        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']
        self.qkv_bias = weights[prefix + '.in_proj_bias']
        self.out_weight = weights[prefix + '.out_proj.weight']
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads

    def split_heads(self, x):
        # TODO-02
        batch, length, width = x.shape
        separated = x.reshape(batch, length, self.heads, self.head_dim)

        return separated.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        # TODO-03
        projected = x @ self.qkv_weight.T + self.qkv_bias

        q = projected[:, :, :self.width]
        k = projected[:, :, self.width:2 * self.width]
        v = projected[:, :, 2 * self.width:]

        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        k_transposed = k.transpose(0, 1, 3, 2)

        scores = q @ k_transposed / np.sqrt(self.head_dim)

        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        row_max = scores.max(axis=-1, keepdims=True)
        shifted = scores - row_max

        exponentials = np.exp(shifted)

        probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)

        attended = probabilities @ v

        merged = attended.transpose(0, 2, 1, 3)

        merged = merged.reshape(x.shape[0], x.shape[1], self.width)

        return merged @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        values = x.reshape(-1)
        activated = []

        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        # TODO-04
        residual = x
        normalized = self.norm1(x)

        attention = self.attention(normalized, causal=causal)

        x = residual + attention

        residual = x
        normalized = self.norm2(x)

        hidden = normalized @ self.fc1_weight.T + self.fc1_bias

        hidden = self.gelu(hidden)

        hidden = hidden @ self.fc2_weight.T + self.fc2_bias

        return residual + hidden

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']

    def patchify(self, images):
        # TODO-01
        batch = images.shape[0]
        gridded = images.reshape(batch, 3, 7, 32, 7, 32)

        gridded = gridded.transpose(0, 2, 4, 1, 3, 5)

        return gridded.reshape(batch, 49, 3072)

    def embed(self, images):
        # TODO-05
        patches = self.patchify(images)

        patches = patches @ self.patch_weight.T

        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        tokens = np.concatenate([cls, patches], axis=1)

        return tokens + self.position

    def __call__(self, images):
        # TODO-06
        x = self.embed(images)

        x = self.pre_norm(x)

        for block in self.blocks:
            x = block(x, causal=False)

        x = x[:, 0]

        x = self.post_norm(x) @ self.projection

        lengths = np.sqrt((x * x).sum(axis=-1, keepdims=True))

        lengths[lengths < 1e-12] = 1e-12

        return x / lengths
