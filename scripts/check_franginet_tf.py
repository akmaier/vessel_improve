#!/usr/bin/env python3
"""Equivalence check of vessel/franginet.py against Fu's TensorFlow Frangi-Net (plan 3b).

Builds Fu's original graph (Code Ocean capsule 5012578, code/FrangiNet_model.py, run under tf.compat.v1), restores his
trained checkpoint (Frangi-Net-vanilla, step 69000, HRF), and feeds the same HRF test image (capsule data 1_d.h5) to it
and to the PyTorch port loaded from the same checkpoint. Reports the maximum absolute differences of the raw vesselness
and of the vessel probability, and the AUC of both against the label within the FOV (output upsampled x4 as in Fu's
train.py). Writes results/step1b/franginet_tf_check.json.
"""
import json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPSULE = "/cluster/shared_dataset/vessels/FrangiNet_CodeOcean_5012578"
CKPT = f"{CAPSULE}/data/ckpt/Frangi-Net-vanilla/69000/model.ckpt"
IMAGE = f"{CAPSULE}/data/1_d.h5"

import h5py
import tensorflow as tf
tf1 = tf.compat.v1
tf1.disable_v2_behavior()
sys.modules["tensorflow"] = tf1  # the capsule code is TF 1.x
sys.path.insert(0, f"{CAPSULE}/code")
from FrangiNet_model import Frangi_Net  # noqa: E402

with h5py.File(IMAGE, "r") as f:
    X, Y, M = f["X"][...], f["Y"][0, :, :, 0], f["M"][0, :, :, 0]

x = tf1.placeholder(tf.float32, [1, X.shape[1], X.shape[2], 1])
is_training = tf1.placeholder(tf.bool, [])
net = Frangi_Net()
logits = net.multi_scale(x, is_training)
prob_tf_op = tf.nn.softmax(logits)[..., 1]
with tf1.Session() as sess:
    tf1.train.Saver().restore(sess, CKPT)
    raw_tf, prob_tf = sess.run([net.raw_vesselness, prob_tf_op], {x: X, is_training: False})
raw_tf, prob_tf = raw_tf[0, :, :, 0], prob_tf[0]

import torch  # noqa: E402
sys.path.insert(0, REPO)
from vessel.franginet import SIGMAS_CAPSULE, FrangiNet, load_tf_checkpoint  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

m = load_tf_checkpoint(FrangiNet(SIGMAS_CAPSULE, bright=False), CKPT).eval().double()
with torch.no_grad():
    xt = torch.from_numpy(X[..., 0]).double()[:, None]
    raw_pt = m.vesselness(xt)[0, 0].numpy()
    prob_pt = torch.sigmoid(m(xt))[0, 0].numpy()

up = lambda a: np.kron(a, np.ones((4, 4)))  # keras UpSampling2D(4), nearest
auc = lambda p: float(roc_auc_score(Y[M > 0] > 0.5, up(p)[M > 0]))
res = {"checkpoint": CKPT, "image": IMAGE, "input_shape": list(X.shape),
       "max_abs_diff_raw_vesselness": float(np.abs(raw_tf - raw_pt).max()),
       "max_abs_diff_probability": float(np.abs(prob_tf - prob_pt).max()),
       "pixels_raw_diff_above_1e-4": int((np.abs(raw_tf - raw_pt) > 1e-4).sum()), "pixels": int(raw_tf.size),
       "p99.99_abs_diff_raw": float(np.percentile(np.abs(raw_tf - raw_pt), 99.99)),
       "raw_vesselness_range_tf": [float(raw_tf.min()), float(raw_tf.max())],
       "auc_tf": auc(prob_tf), "auc_pytorch": auc(prob_pt)}
os.makedirs(f"{REPO}/results/step1b", exist_ok=True)
json.dump(res, open(f"{REPO}/results/step1b/franginet_tf_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))
