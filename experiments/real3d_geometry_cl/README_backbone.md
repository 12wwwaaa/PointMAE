# Standard Attention Backbone Checkpoint

Deployed on 2026-11-18 to /data/lxw/C3DAD:

- models/backbones/pointmae_standard.py
- tools/check_standard_pointmae.py
- experiments/real3d_geometry_cl/backbone_smoke_1024.json
- experiments/real3d_geometry_cl/backbone_smoke_8192.json

The backbone and stateless reconstruction milestones are complete, not a
completed continual learning method. The existing config.template.yaml still
refers to the old model. No formal training was launched.

Also deployed:

- models/reconstructions/masked_latent.py
- tools/check_masked_latent.py
- experiments/real3d_geometry_cl/model.smoke.yaml (architecture-only config)
- experiments/real3d_geometry_cl/reconstruction_smoke_8192.json

The decoder has 4247936 trainable parameters. It uses 128 learned latent queries,
one visible-context cross attention block, two latent self attention blocks,
and two position-query cross attention decoder blocks. Each training sample
masks one quarter of token features, predicts only those targets, and minimizes
their channel-mean squared reconstruction error. Evaluation uses four fixed
folds to reconstruct every token from the other folds. Scoring is channel L2
reconstruction error. Neither the decoder nor this config uses KAA or RPP.
There is no classification head and no cls-ACC measurement.

Real-cloud verification passed at 8192 tokens: five fixed-mask AdamW updates
reduced MSE from 1.0141331 to 0.6497439. Peak allocated memory was 6369.48 MiB;
reserved memory was 8408 MiB for the full check. This proves optimization can
run, not anomaly detection performance. Tests also verified target-feature
perturbations cannot affect their predicted features with context held fixed,
context perturbations do affect predictions, evaluation covers all tokens,
evaluation is independent of previously processed samples, masks with uneven
fold sizes work, all parameter gradients are finite, the backbone is unchanged,
and end-to-end ModelHelper results agree with cached-feature decoding.

The masking blocks direct copying inside the decoder. It does not guarantee
that target information is absent from visible frozen features: grouping can
overlap and the frozen backbone has global attention. Four-fold scoring depends
on token ordering. Raw-input blind-spot, rotation invariance, and anomaly
sensitivity have not been demonstrated. This Perceiver-style masked baseline
is not itself claimed as an original contribution.

## Design

Frozen standard softmax attention with query chunks of 256. Every query sees
all keys, so this is global attention, not a local attention approximation.
The repository patch encoder, FPS and KNN grouping are reused. Pretrained CLS
token and CLS position are included. The default feature is the normalized
12th block output (zero-based layer 11), with 384 channels. No class name,
registration template or task identifier is required in forward(). Input
coordinates are centered, without rescaling or registration.

The variant loads all 174 tensors of pretrain_ckp/modelnet_8k.pth strictly,
including the unused pretrained classification head. It is not certified as an
exact reproduction of the official PointMAE implementation. The original
C3DAD backbone returns the 4th block under its default settings and omits CLS
tokens; changing these settings changes the representation and must be
controlled in subsequent comparisons.

## Verification

GPU 4, RTX 4090 D; torch 1.13.0+cu117; one training cloud:
/data/lxw/datasets/real3D_down/fish/train/147_template.pcd (150000 points).

| Groups | Forward seconds | Peak allocated MiB | Peak reserved MiB |
| --- | --- | --- | --- |
| 1024 | 0.9665 | 923.26 | 1332 |
| 8192 | 2.3124 | 6260.44 | 8342 |

These are single-cloud smoke measurements, not runtime benchmark averages or
full training memory measurements. Both runs passed dense-vs-chunked CPU
float64 attention output and gradient checks, strict weight loading, finite
output and shape checks, center-index coordinate agreement, neighbor index
bounds, frozen mode enforcement, exact repeated forward results, unchanged
state_dict and unchanged CPU/CUDA RNG state during forward. Input omitted
clsname. Source hashes are recorded in the JSON reports.

Reproduce from repository root, using an available GPU:

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /data/lxw/ENTER/envs/CL3AD/bin/python tools/check_standard_pointmae.py \
  --checkpoint pretrain_ckp/modelnet_8k.pth \
  --pointcloud /data/lxw/datasets/real3D_down/fish/train/147_template.pcd \
  --groups 8192 \
  --output experiments/real3d_geometry_cl/backbone_smoke_8192.json
```

## Remaining Work

Implement an independent sequential training entry point with task-aware
checkpointing and cumulative evaluation. Compare sequential learning, EWC and
fixed-budget replay using the same new architecture and preprocessing. Only
then evaluate the proposed normal-neighborhood and detection-function
preservation mechanisms. Replacing the backbone alone is not a research
novelty claim and these checks provide no anomaly detection accuracy evidence.
