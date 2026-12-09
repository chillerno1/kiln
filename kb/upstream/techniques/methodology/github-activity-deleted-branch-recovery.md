---
id: github-activity-deleted-branch-recovery
name: Recover deleted branches via the GitHub repo activity endpoint
category: methodology
secondary_categories: []
summary: GitHub's repos/<owner>/<repo>/activity endpoint lists every branch creation, push,
  force-push and deletion with full before/after SHAs, and GitHub keeps serving those commits by
  SHA, so a competitor's deleted branches (with measured numbers in their commit messages) can be
  fetched back.
hardware:
  - n/a
hardware_features: []
model_features: []
models:
  - Muse Spark challenge model
bottleneck: other
related:
  - competitor-engine-mining
  - public-source-watch-research-rotation
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: All 253 deleted okc/* branches of ZhimaoL/sglang recovered (310 SHAs fetched, 632 commits by
      Zhimao Liu, about 600 commit messages with measured numbers); the public events feed had shown
      only 54 events
lineage:
  origin: "Original to the Muse kernel research sweep: the task prompt suggested the public events
    feed; the Claude sweep subagent switched to the repo activity endpoint, which kept the deleted
    refs"
  credit:
    - Claude sweep subagent (Muse research, 2026-11-01)
    - ZhimaoL / Zhimao Liu (author of the recovered commits)
  confidence: high
  source_urls:
    - https://github.com/ZhimaoL/sglang.git
---

## What it does

During the Muse Spark Open Kernel Challenge (OKC), the team ZhimaoL (Zhimao Liu, decode_layer score 2.328 at the
time, the only higher-ranked team with public code) worked in 253 `okc/*` branches of a public SGLang fork and then
deleted all of them on 2026-10-31 PT. The commit messages carried their measured numbers. GitHub's
repository activity endpoint still listed every branch event with full SHAs, and GitHub still served the commits
by SHA, so the whole history could be fetched into a local clone and grepped.

## How it works

1. List the activity, paginated:
   `gh api --paginate "repos/<owner>/<repo>/activity?per_page=100"`. Each entry has `timestamp`, `activity_type`
   (`branch_creation`, `push`, `force_push`, `branch_deletion`), `ref`, `before` and `after`. The paginated output
   is several concatenated JSON arrays, so parse it with `json.JSONDecoder().raw_decode` in a loop.
   `time_period=quarter` widens the window when sweeping many forks.
2. Build the SHA list. For each branch, the last tip is `after` of its last non-deletion event, or `before` of its
   deletion event. Every other non-zero `before`/`after` SHA is an intermediate push (a force-pushed-over state).
3. Test one SHA with `gh api repos/<owner>/<repo>/commits/<sha>`. A 200 response with files means it is still
   served.
4. Fetch into a fresh repo with explicit refspecs: `<sha>:refs/heads/<branch>` for branch tips and
   `<sha>:refs/hist/<sha12>` for intermediate pushes, using
   `git fetch --no-tags --shallow-since=<fork date> origin <refspecs>`.
5. Mine it: `git log --all --author=Zhimao --format=%B | grep -i <topic>` and
   `git show okc/<branch>:<path>` for files.

The same sweep ran the activity endpoint on 84 team forks of sglang, flashinfer, vllm, cutlass, triton, cccl,
DeepGEMM and others. Only [ZhimaoL/sglang](<https://github.com/zhimaol/sglang>) had OKC refs.

## Why it fits the hardware and the model

Not hardware-specific. It pays off in a contest or ecosystem where competitors develop in public forks and delete
branches afterward, and where their commit messages record measurements. In this case the recovered code covered
the serving track (8x H200 TP8/EP8, DFlash drafts, verify q_len 8) and kernel designs that the team then compared
against its own: the NVFP4 W4A16 "st pair" MoE kernel, the "pg" persistent grouped GEMM, the 8-bit block-scale
codes, the FP8 verify-attention VFG/VP2 kernels and the fmha7 N72 prefill kernel.

## Results

| Project | Measured |
|---|---|
| muse-kernel | 253 branch tips under `refs/heads/okc/*` plus 57 intermediate pushes under `refs/hist/*` (310 SHAs), 632 commits by Zhimao Liu, about 600 commit messages with numbers. The public events feed showed only 54 events for the same account. Commit dates: 2026-10-23 05:21 to 2026-10-31 09:10 PDT. |

## Tradeoffs and pitfalls

- The public events API (`users/<name>/events/public`) keeps at most 300 events over 90 days. Heavy users show only
  their last few days there, and it does not reliably carry deleted refs. The task prompt suggested the events feed
  first; the activity endpoint worked better.
- Fetching from a huge upstream fork is slow. The first attempt borrowed objects through an `alternates` file
  pointing at an existing sglang clone with `fetch.negotiationAlgorithm skipping`. The working approach removed
  both and used `--shallow-since=2026-10-08` (the fork date), so only the recent history came down.
- The endpoint shows only public repos. Private repos stay invisible even when a public README links to them (the
  sweep found `caoshiyi/eat-kernels` named publicly and returning 404).
- GitHub can garbage-collect unreachable objects eventually, so fetch soon after a deletion.
- Licensing still applies: [ZhimaoL/sglang](<https://github.com/zhimaol/sglang>) is an Apache-2.0 SGLang fork. A sibling research agent also queried
  Software Heritage (`archive.softwareheritage.org/api/1/origin/.../visits/`) as a second archive source.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang.git>)

## Related techniques

- [Competitor engine mining waves](<./competitor-engine-mining.md>)
- [Continuous public-source watch and research rotation](<./public-source-watch-research-rotation.md>)

<!-- END GENERATED REFERENCES -->
