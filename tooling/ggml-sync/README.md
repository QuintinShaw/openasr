# ggml submodule sync

The ggml backend is vendored as a git submodule at
`crates/openasr-core/third_party/openasr-ggml` (a submodule of the
`QuintinShaw/openasr-ggml` fork). `crates/openasr-core/build.rs` compiles it from
source with CMake, so the vendored tree is the real backend, not a mirror.

## Pin shape

Every pin is **one clean upstream `ggml-org/ggml` commit plus a small stack of
OpenASR-local patches** on top. Keeping the pin in that shape (clean base +
reviewed delta, no merge commits) is what lets a sync be a mechanical replay
instead of a history untangle.

Review the delta against `ggml-org/ggml` at `1b7fc2e968acd728a254926a97e673ce375e0942`
by contract, not commit count. Keep a patch only while its callers require it:

1. Load verified plugins by exact path. On Windows restrict dependency lookup
   to the DLL directory, System32 and explicit user directories. Validate
   provider, driver, physical device identity and ABI before dispatch.
2. Filter `GGML_LOG_LEVEL_DEBUG` spam unless `GGML_DEBUG` / `OPENASR_GGML_DEBUG`.
3. Precompile and embed capability-matched Metal libraries when a complete
   Metal 3.1/4.0 build toolchain is available; otherwise preserve the portable
   runtime-source fallback.
4. Use upstream pipeline creation and the in-process cache. The optional
   `GGML_METAL_PIPELINE_CACHE*` disk archive is retired: it grew across models
   and added cold-start I/O. Existing cache files are left untouched.
5. Default Metal residency sets on for Tensor-API devices and Apple-Silicon
   macOS GPUs; keep the conservative non-Tensor default on mobile and other
   devices (`GGML_METAL_RESIDENCY_ENABLE` / `GGML_METAL_NO_RESIDENCY` override).
6. CPU-only fused Transformer-XL relative-position attention
   (`GGML_OP_FLASH_ATTN_REL_POS` / `ggml_flash_attn_rel_pos`): content +
   relative scores with online softmax, no T x T materialization. Non-CPU
   backends leave the op unsupported.
7. Decoder argmax must select the first maximum and reject non-finite rows;
   ordinary argmax is not a substitute. X-ASR uses fused F32 Swoosh; Vulkan
   rejects half inputs rather than exceeding the error bound. Pyannote
   uses forward and reverse LSTM sequences. Check temporary storage, gate
   order, precision and backend fallback before replacing these with subgraphs.
8. Keep bounded GGUF parsing, checked graph allocation, frozen split plans,
   memory quotes and release evidence. The scheduler uses a fixed admitted
   capacity, not upstream automatic growth or shared child buffers. Linux CPU
   and BLAS prefer MemAvailable and fall back to sysinfo.
9. Preserve status propagation through async transfers, cancellation, drain
   and teardown. Graph capture capability and memory health are device facts,
   not properties inferred from a backend name.

The portable Linux x86-64 GNU CPU build also requests `OPENASR_Q8_0_SGEMM`.
It reuses the existing llamafile kernel only after F32 activation conversion for
multi-column Q8_0 weights, with OpenMP and the AVX2 build variant. Keep
`GGML_LLAMAFILE=OFF`: the unrestricted switch also changes other types and
is not an equivalent replacement. On sync, check both dispatch sites, the
reference path, single-column fallback, and parity across thread counts. Drop
the local selector when upstream provides equivalent dispatch and the same
quality and performance checks pass.

`x86_64-unknown-linux-gnu` Cargo builds with OpenMP enabled and no CUDA,
Vulkan, HIP or SYCL feature request the direct F16 × F32 multi-column path
by default. Set `OPENASR_F16_SGEMM=0` at build time to opt out. Other builds
keep their previous dispatch. An eligible request fails after configure unless
ggml registers and enables the option as a CMake `BOOL`. If it fails, use a
pin with F16 SGEMM support or explicitly disable the option.

`OPENASR_F16_SGEMM:BOOL=ON` confirms the option, not dispatch. ggml requires a
non-cross Linux x86-64 static CPU-only build with GNU C/C++ and detected
OpenMP. The CPU variant must be native or portable AVX2/F16C/FMA without AVX-VNNI
or AVX-512 variants; the compiled code must expose AVX2, F16C and FMA. At run
time, the direct path requires a non-reference F16 × contiguous F32 matmul with
F32 output, multiple columns and supported strides and tile shape; otherwise
the existing fallback applies. Keep unrestricted `GGML_LLAMAFILE=OFF`.

On sync, verify the CPU compile definition and ISA flags (for example in
`compile_commands.json` with `CMAKE_EXPORT_COMPILE_COMMANDS=ON`). For a
standalone static ggml build, configure with `-DBUILD_SHARED_LIBS=OFF
-DGGML_OPENMP=ON -DOPENASR_F16_SGEMM=ON -DGGML_LLAMAFILE=OFF
-DGGML_BUILD_TESTS=ON`. Build the `test-cpu-f16-sgemm` target and run it with
CTest to verify successful dispatch and the fallback cases. For the portable
lane, select `GGML_NATIVE=OFF` explicitly and retain AVX2, FMA, F16C and
`OPENASR_Q8_0_SGEMM=ON`; enabling tests does not change `GGML_NATIVE`. Drop the
local selector only when upstream provides equivalent dispatch and the same
quality and performance checks pass.

Use upstream `gguf_get_tensor_ne` and `ggml_prec_set_acc` directly. Check
precision setter failures. `GGML_TYPE_COUNT` is not a dense range: reject
unassigned IDs before touching native traits. An upstream type is not
permission to accept a new pack format.

Deliberately **not** carried on the pin:

- `metal-bin-f16` (F16 ADD/SUB/MUL/DIV) lives on the fork branch
  `oasr/metal-bin-f16`; F16 activation was ruled out and it duplicates upstream
  PR staging. Left off on purpose.
- `ggml_norm_back` / CONT-backward training ops -- OpenASR is inference-only and
  never references them; dropped to shrink the delta.

## Syncing to a newer upstream

```bash
git submodule update --init crates/openasr-core/third_party/openasr-ggml
tooling/ggml-sync/sync.sh --dry-run                 # fetch + print the plan
tooling/ggml-sync/sync.sh                            # replay onto upstream/master
# or pin it: tooling/ggml-sync/sync.sh --target <sha>
```

`sync.sh` derives the patch stack from the current pin
(`merge-base(target, pin)..pin`, non-merge, oldest first), checks out the target
upstream commit on a new branch in the submodule, and cherry-picks the stack
back. On a conflict it stops with the offending patch named so you can resolve,
`--continue`, or `--skip` (when upstream has subsumed a patch). It **does not**
commit, bump the superproject gitlink, or push -- those stay manual.

After a clean replay:

1. Build + run the full regression from the superproject
   (`cargo build`, `cargo nextest run --workspace`, `cargo test --workspace --doc`,
   `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`), plus the
   Metal depthwise smoke and, where model packs are available, the family
   golden/parity suites.
2. Verify the final commit, not just the source tree. The plugin host ABI
   fingerprint includes the ggml revision, headers and FFI. Rebuild and
   qualify matching signed GPU artifacts; never substitute an old revision
   or edit existing signed catalogs to make a candidate load.
3. Only then record the new pin:
   `git add crates/openasr-core/third_party/openasr-ggml`.

## When CONV_2D_DW-style upstream ops land

Upstream gaining a native op (e.g. the Metal `GGML_OP_CONV_2D_DW` kernel) can let
a downstream detour retire. After a sync, check whether any backend-conditional
op routing in `crates/openasr-core/src/ggml_runtime/cpu_graph.rs` can collapse to
the now-native op, and drop the fallback rather than leaving both paths.
