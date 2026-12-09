---
id: cluster-scheduling-policy-spread
name: Cluster scheduling policy spread for small clusters (rejected on H200 decode)
category: low-level-gpu
secondary_categories:
  - launch-fusion
summary: Set the CUDA cluster scheduling policy to spread on existing thread-block clusters so they
  land on different GPCs instead of packing; a host-only change that was flat or negative both times
  it was measured on the Muse decode layer.
hardware:
  - H200 (sm_90a)
hardware_features:
  - thread-block clusters
  - cudaLaunchAttributeClusterSchedulingPolicyPreference
  - cudaClusterSchedulingPolicySpread
model_features:
  - three-CTA QKV128 projection clusters
  - eight-CTA residual-boundary norm clusters
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge model)
bottleneck: latency/launch
related:
  - cluster-dsmem-boundary-norm
  - cluster-dsmem-split-merge
  - tpc-pairing-load-combining
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: QKV128 targeted verify16 Screen .9964 CI[.9942,1.0053] (sliding .9961, full .9997); norm
      clusters full12 fixed3 groups 1.000193/1.000211/1.000149, below the .30% floor
lineage:
  origin: original to the project's Muse hj lanes (smallt and rw), using the CUDA launch attribute
  credit:
    - the project's Muse hj Codex lanes (smallt, rw)
  confidence: high
  source_urls: []
---

## What it does

CUDA lets a launch ask the hardware to spread thread-block clusters across GPCs rather than placing them compactly.
The idea is that compact placement can concentrate several clusters, or a cluster and a PDL successor, on one GPC
and delay admission, while spreading balances the load. The change touches only the host launch attribute; kernels,
grids, buffers and arithmetic stay the same.

## How it works

Add the cluster scheduling policy launch attribute with the spread value to the existing cluster launch. No new graph
nodes or device code are added. Because the effect depends on what else is resident, it has to be measured in the
whole layer, with predecessors and successors admitted the way the graph admits them.

## Why it fits the hardware and the model

H200 has 132 SMs in GPCs; small clusters (three CTAs for QKV128, eight for the residual-boundary norm) leave most of the
GPU free, so placement could matter for how fast the next kernel's CTAs are admitted. In practice the default placement
was already as good.

## Results

On the Muse decode layer (Nov 4, 2026), smallt spread the 36 three-CTA QKV128 clusters (108 CTAs) and measured a
targeted verify-16 Screen of .9964 with CI [.9942, 1.0053] (sliding .9961, full .9997). rw spread the eight-CTA
norm/carry clusters at T8/16/32, which sit beside dense PDL successors, and measured full12 fixed-group medians of
1.000193/1.000211/1.000149, below the .30% floor. Both leads closed with no scheduling-policy sweep.

## Tradeoffs and pitfalls

- An isolated norm kernel cannot show the effect, because it lacks the residency of its predecessor and successor;
  only whole-layer pairs count.
- The change is free to try but gave nothing here; treat it as a placement check, not a lever.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Cluster-split layer-boundary norm with DSMEM reduction](<../launch-fusion/cluster-dsmem-boundary-norm.md>)
- [Split merge through thread-block cluster distributed shared memory](<../attention-kernels/cluster-dsmem-split-merge.md>)
- [TPC pairing: CTAs sharing a weight tile combine identical loads](<./tpc-pairing-load-combining.md>)

<!-- END GENERATED REFERENCES -->
