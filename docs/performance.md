# Performance

How to write and measure code that runs per case, per plan, per agent or per simulation step. The
usual cause of slow code here is overhead: many small calls, each with its own setup, GPU launch
and copy.

## Batch the work

- **Call a kernel once over the batch.**

  ```python
  # Slow: one launch per plan
  for plan in plans:
      box_border_distance(plan[None], borders)

  # Fast: one launch
  box_border_distance(plans, borders)
  ```

- **Score a chunk of cases in one call.** Runners pass the whole chunk to `evaluate_batch`. When a
  batch fails, split it in halves to find the bad case.
- **Batch across scenes too.** Stack inputs of one shape. Rows that differ in number, such as the
  map lines near each scene, can be padded with zeros if the kernel reads a zero row as absent
  (`scenes_batch` and `zero_rows_absent` in `evaluation/evaluators/behavior/base.py`). Keep scenes
  separate when padding to the largest one would cost more than it saves.
- **Prepare a scene's inputs together.** Collect the map lines it needs, then transform and filter
  them in one call.
- **Do not copy shared data.** Pass one scene's lanes or borders with batch dimension 1 and let the
  kernel broadcast, instead of repeating them per row.
- **Make the fast path the default.** A slower reference implementation exists to check the fast one;
  configurations do not select it.
- **Bound the batch.** Chunk large inputs (`scoring_batch_size`), since several processes may share
  a GPU.

## Keep the GPU busy

- **Create tensors on the caller's device**: `torch.as_tensor(x, device=device)`. A bare
  `torch.from_numpy(x)` stays on the CPU, and so does the kernel that reads it.
- **Choose devices in one place.** `common.devices.resolve_device` turns `auto`, `cpu`, `cuda` or
  `cuda:N` into a device. `auto` is the default everywhere, and `--launch-ranks` gives each rank its
  own GPU.
- **Do not read values one at a time.** `.item()`, `float(t[i])` and `if t.any():` each wait for the
  GPU. Copy the result once (`values = t.cpu().tolist()`), then index the list.
- **Avoid loops of tiny operations** over time steps or lane slots. Use a cumulative sum or product,
  compose the steps in a logarithmic scan, or replay the loop as a CUDA graph.
- **Prefer a closed form to a search.** An iterative search per frame repeats the whole computation
  every iteration.
- **Use float64 where results depend on it**: map-frame coordinates, and scoring, so that CPU and
  GPU agree. Use float32 for local coordinates elsewhere; float64 is much slower on most GPUs.

## On the CPU

- **Use processes for Python-heavy work.** Threads share the GIL, so they help only while the work
  waits for IO or runs outside Python. Keep `OMP_NUM_THREADS` small when several ranks share a
  machine.
- **Read data in blocks.** Open a file once and read contiguous slices. Reuse `ScenePrefetcher`
  instead of reopening files per frame, and `SceneSource`'s decoded maps (`map_cache_size`).
- **Say when a component must stay on the CPU**, in the code and with the reason, as `torch_kernel`
  does for the behavior evaluators.

## Measuring

Profile before you optimise; the slow part is often not where the code suggests.

1. Use the CI recording or a generated scene, with a real batch size, and warm up first.
2. Time each stage with `common.timing.StageTimer`, which synchronises the GPU around each span.
   `t4e2e evaluate-closed-loop --timing` writes these times for a job.
3. Profile all threads (`py-spy record --threads`). `cProfile` sees only the calling thread.
4. Check that the results are unchanged, on CPU and GPU, and note the largest difference.

A pull request that changes a hot path has a **Speed** section, measured on
[public or generated data](../AGENTS.md#public-repository-keep-private-data-out) only, with:

- the command, the data, the batch size and the hardware;
- a table of the stages you touched, before and after, in ms per case;
- the time of one model inference on the same batch. An internal model is fine, but do not name it
  or show its path or config. A stage slower than the model is a bottleneck: fix it or explain it;
- the largest difference in the results;
- any per-item Python loop or CPU-only step that remains, and why.

If you have no GPU or model to measure with, say so in the pull request.
