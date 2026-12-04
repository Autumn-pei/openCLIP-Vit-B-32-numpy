import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        # TODO-08
        transposed = texts.T

        return images @ transposed

    def contrastive_loss(self, images, texts):
        # TODO-09
        scores = self.similarity(images, texts)

        scale = np.exp(self.weights['logit_scale'])

        logits = scores * scale

        losses = []
        for direction in (logits, logits.T):
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            exponentials = np.exp(shifted)
            totals = exponentials.sum(axis=1)

            row_losses = [math.log(float(totals[index])) - float(shifted[index, index])
                          for index in range(totals.shape[0])]

            losses.append(sum(row_losses) / len(row_losses))

        return float((losses[0] + losses[1]) / 2.0)

    def rank(self, scores):
        order = list(range(len(scores)))

        order.sort(key=lambda index: -float(scores[index]))

        return np.array(order, dtype='int64')
