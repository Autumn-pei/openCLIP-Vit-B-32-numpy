import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import json
import time
from pathlib import Path
import numpy as np
from clip import CLIP

root = Path(__file__).resolve().parent
t0 = time.perf_counter()
model = CLIP()
load_time = time.perf_counter() - t0

print('metadata:', json.dumps(model.metadata, ensure_ascii=False)[:600])
print('num weight arrays:', len(model.weights))
total = sum(v.size for v in model.weights.values())
print('total params:', total)

demo = json.loads((root / 'demo_data/cases.json').read_text(encoding='utf-8'))
gallery = demo['gallery']
texts_in = [row['text'] for row in gallery]

paths = [root / 'demo_data' / row['image'] for row in gallery]

t0 = time.perf_counter()
images = np.concatenate([model.encode_image(p) for p in paths])
image_time = time.perf_counter() - t0

t0 = time.perf_counter()
texts = model.encode_text(texts_in)
text_time = time.perf_counter() - t0

print(f'image tower: {image_time:.2f}s total, {image_time/len(paths):.3f}s per image')
print(f'text  tower: {text_time:.2f}s total, {text_time/len(texts_in):.3f}s per text')

ref = np.load(root / 'demo_data/reference.npz')
print('max abs diff image:', np.abs(images - ref['image_embeddings']).max())
print('max abs diff text :', np.abs(texts - ref['text_embeddings']).max())
print('image norm range:', images.min(), images.max())
print('text  norm range:', texts.min(), texts.max())

S = model.similarity(images, texts)
print('similarity matrix shape:', S.shape)
print('diag mean:', S.diagonal().mean(), 'offdiag mean:', S[~np.eye(len(S), dtype=bool)].mean())
print('diag min/max:', S.diagonal().min(), S.diagonal().max())

t2i = (S.argmax(axis=1) == np.arange(len(S))).mean()
i2t = (S.argmax(axis=0) == np.arange(len(S))).mean()
def topk(mat, k):
    hit = 0
    for i in range(mat.shape[0]):
        if i in np.argsort(-mat[i])[:k]:
            hit += 1
    return hit / mat.shape[0]
print('T2I top1:', t2i, 'top5:', topk(S, 5))
print('I2T top1:', i2t, 'top5:', topk(S.T, 5))

for case in demo['cases']:
    i = case['query_index']
    if case['direction'] == 'text_to_image':
        scores = S[:, i].copy()
    else:
        scores = S[i, :].copy()
    order = np.argsort(-scores)
    best, second = order[0], order[1]
    print(case['case_id'], case['direction'], 'correct', i, 'top1', best,
          'score %.4f' % scores[best], 'runner %.4f' % scores[second],
          'margin %.4f' % (scores[best] - scores[second]))

perm = np.random.default_rng(0).permutation(len(texts))
print('paired loss:', model.contrastive_loss(images, texts))
print('shuffled loss:', model.contrastive_loss(images, texts[perm]))
print('logit_scale:', float(np.exp(model.weights['logit_scale'])))
