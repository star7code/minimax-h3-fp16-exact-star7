# Changelog

## 2.0.16 - 2026-12-11

- Bypass `comfy_aimdo`'s `malloc_graph` memory compiler (`comfy.model_prefetch.malloc_graph_enabled` and `comfy.cli_args.args.disable_comfy_compiler`) strictly during patched MiniMax H3 forward passes (`APPLY_MODEL` and `DIFFUSION_MODEL` wrappers), restoring original settings in `finally` so other models and DynamicVRAM remain unaffected.
- Fixes `RuntimeError: aimdo memory compile error` in `prefetch_queue_pop` -> `malloc_graph.iterate` on ComfyUI 0.43.0+ with `comfy-aimdo` 0.6.0+.

## 2.0.15 - 2026-09-18

- Replace Chinese and English examples with the 0919 workflow and this project's MiniMaxH3FP16LoaderStar7 loader.
- Include optional HD and Face Repair before independent chunked decoding; examples require minimax-h3-chunk-star7 >= 2.16.2. Loader runtime is unchanged.

## 2.0.14 - 2026-09-17

- Accept ComfyUI 0.36 H3 block attention overrides and execute the supplied
  attention callable after FP16 normalization, preserving VSA and other block
  replacements under FP16 Exact protection.

## 2.0.13 - 2026-09-16

- Synchronized the packaged Chinese and English examples with the current
  general H3 workflow. Optional second-pass refinement remains disabled by
  default, so both examples can be used directly as normal generation workflows.
- Replaced the old face-repair decode path with optional one-click HD refinement
  and independent chunked H3 decoding.

## 2.0.12 - 2026-09-04

- Added the same process-wide `comfyui-minimax-h3-turing` isolation used by
  the enhanced loader. Conflicting H3 class hooks are restored before model
  construction, and already-wrapped instance forwards are removed safely.
- The warning is plain English for reliable Windows-console output and clearly
  instructs users to disable the conflicting plugin and restart ComfyUI.

## 2.0.11 - 2026-09-04

- Added compatibility for commercial TE-Speed-MiniMaxH3 cache acceleration.
  Only the TE cache/residual carrier is promoted to FP32; H3 block recomputation
  remains on the protected FP16/INT8 path.
- The keyed boundary wrapper is also retained when an already-patched H3 model
  is passed through the loader, while ordinary and open-source cache paths are
  left unchanged.

## 2.0.10 - 2026-09-01

- Replaced the RTX 20-series-specific examples with one universal Chinese
  workflow and one fully translated English workflow. The same graph now uses
  the loader's protected FP16 policy on SM75 and safe BF16 correction on SM80+.
- Refreshed workflow notes for current chunk, preview, reference-media, export,
  LoRA, and launcher-precision behavior.

## 2.0.9 - 2026-08-31

- SM80+ 与增强载入项目保持相同策略：无论启动器是否全局开启 FP16，均只
  针对 H3 显式纠正为原生 BF16，并在日志说明未安装 FP16 repair wrappers。
- SM75 FP16 Exact、量化权重分发和历史工作流行为保持不变。

## 2.0.8 - 2026-08-29

- Added a complete English README and an English RTX 20-series example
  workflow while preserving the original workflow topology and runtime values.

## 2.0.7 - 2026-08-25

- Reaffirmed this project as the sole owner of the MiniMax H3 FP16 Exact
  compute-dtype, FP32 residual/SwiGLU, condition projection, and power-of-two
  `out_proj`/`fc2` overflow repairs.
- SM80+ remains a zero-patch path and now logs explicitly that native BF16
  architectures need no repair and the model is left unchanged.

## 2.0.6 - 2026-08-19

- Updated the packaged RTX 20-series workflow to the final chunk-node defaults
  and set `RandomNoise` to randomize after every generation. Both positional
  and named seed-mode values now agree across ComfyUI frontend versions.

## 2.0.5 - 2026-08-17

- Marked the legacy post-load `MiniMax H3 FP16 Exact Fix` node as deprecated
  so it is hidden from new-node search while old workflows remain compatible.

## 2.0.4 - 2026-08-17

- Added automatic support for native MiniMax H3 checkpoints wrapped with a
  `model.diffusion_model.` prefix and legacy file-level quantization metadata.
- Verified full loading of the third-party `10Eros_Max` INT8/ConvRot model as
  native FP16 MixedPrecisionOps: 50 blocks and 200 ConvRot layers.
- Preserved the existing behavior for official unprefixed checkpoints and
  checkpoints that already contain embedded `comfy_quant` configurations.

## 2.0.3 - 2026-08-15

- Replaced the external Jjk-Nodes prompt box in the packaged workflow with ComfyUI's built-in multiline text node.
- Preserved the prompt node ID, position, size, content, and downstream link.

## 2.0.2 - 2026-08-15

- Removed NVIDIA RTX Video Super Resolution from the packaged RTX 20-series workflow.
- Connected VAE decode directly to video output for a model-free postprocessing path.

## 2.0.1 - 2026-08-15

- Added a packaged RTX 20-series FP16 + activation-chunk example workflow.
- Added Chinese setup, dependency, attention-backend, and connection guidance.
- Added Registry metadata to the bundled workflow and removed the local reference-image filename.

## 2.0.0 - 2026-08-15

- Added the recommended creation-time `MiniMax H3 Native FP16 Loader - Star7`.
- Preserved MixedPrecisionOps INT8/ConvRot dispatch by keeping forced weight casting disabled for quantized models.
- Made the existing `MODEL -> MODEL` node quantization-aware without changing its class ID.
- Added concise backend, mode, force-cast, weight-patch, and block-count diagnostics.
- Documented the difference between creation-time FP16, post-load FP16, and quantized compute.
- Documented the dynamic/low-VRAM LoRA dequantization caveat.

## 1.0.0 - 2026-08-14

- Initial public release.
- Added a workflow-scoped `MODEL -> MODEL` MiniMax H3 FP16 exact-math patch.
- Preserved FP32 residual math and exact power-of-two overflow protection.
- Added automatic bypass for native-BF16 NVIDIA GPUs and slow-FP16 sm61 GPUs.
- Added Comfy Registry metadata and upstream attribution.
