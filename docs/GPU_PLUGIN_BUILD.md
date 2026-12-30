# Building the GPU backend plugins (Vulkan / HIP / CUDA)

OpenASR's terminal Windows topology is one CPU-neutral `GGML_BACKEND_DL` host.
`ggml-base.dll`, `ggml.dll`, and the CPU variants are installer-owned; Vulkan,
CUDA, and HIP are all optional signed open-core provider packs. The host loads
only its verified CPU modules from the application directory. It may load one
provider from its verified, content-addressed directory under
`OPENASR_HOME/backends/` only after the signed catalog marks that exact pack
`activated`. It never chooses a first enumerated GPU, scans every installed
pack, or accepts a module merely because its filename looks compatible.

## Offline CUDA candidate install check (no release)

This operator-only check installs **one inert sm_86 cell** in a disposable
home using the Core local-file installer. It does not sign the DLL, load a GPU,
change the CLI selection, issue qualification receipts or update the live
catalog. The reserved `https://candidate.openasr.invalid/v1/catalog.json`
identity is for signature binding only. No server, tag or release is involved.

Use a reviewed checkout with cached Cargo dependencies, Python 3.11+ and
private staging outside the checkout. Build the neutral host and shared CUDA
plugin against the same ABI contract. Use the neutral host's ABI JSON, the plugin's
build JSON and final DLL bytes (including any required Authenticode signature).
Name the DLL `openasr-<version>-windows-x86_64-cuda-shared-plugin.dll`.
The ZIP and its unpacked tree must contain only `cudart64_12.dll`,
`cublas64_12.dll` and `cublasLt64_12.dll` at the root. Verify their vendor
origin and license separately. Keep just the DLL and ZIP in the payload folder.

```bash
inputs=("$version" "$build_manifest" "$host_abi" "$plugin" "$vendor_zip" "$vendor_tree")
bash scripts/sign-private-cuda-candidate.sh review "$stage/review" "${inputs[@]}"
# Independently check the host, target, source revision, file hashes and catalog
# digest. Only the authorized local signer runs the next step, never CI.
bash scripts/sign-private-cuda-candidate.sh "$reviewed_sha256" "$stage/signed" "${inputs[@]}"
```

Both output directories must be new. The second invocation uses the existing
local catalog signer, regenerates the candidate and requires the reviewed hash.
Never supply a seed on the command line or transfer it to the test host.
Transfer only the signed catalog pair and the two payloads. Carry the reviewed
digest separately. On the matching neutral Windows MSVC build, with the
installer-owned ggml host DLLs available and an isolated temporary directory:

```powershell
cargo build --offline --locked --release -p openasr-cli --example private_cuda_install
if ($LASTEXITCODE) { throw 'Build failed' }
& .\target\release\examples\private_cuda_install.exe install $signed $reviewedSha256 $payloads
if ($LASTEXITCODE) { throw 'Private install failed' }
```

Use the actual Cargo target directory if overridden. Require the
`private_install_verified` event, matching artifact and host fingerprints,
`activated: false` and `hardware_qualified: false`. The production catalog key
is mandatory; neither a local development signature nor the live catalog pair
is a candidate. Repeat review and signing if any input changes.

### Optional private device probe

Only on an approved Windows sm_86 test machine, use `probe` instead of
`install` with the same three arguments and `OPENASR_OFFLINE=1`. Use an
isolated `TEMP`/`TMP`. The probe first performs the same installation, then
uses Core's scoped qualification API to verify the live device and driver.
Only a successful probe retains its new temporary home for subsequent tests.
Pass the returned `home` and `scope` as `OPENASR_HOME` and
`OPENASR_BACKEND_QUALIFICATION_SCOPE` to offline child processes. Set
`OPENASR_CATALOG_FILE` to that home's `catalog.json` and
`OPENASR_CATALOG_IDENTITY` to the private HTTPS identity above. Never set a
development override. Require an actual CUDA device and CUDA compute nodes in
`bench-receipt short-audio` output, not just a requested placement. Compare
against an independent CPU receipt with identical input hashes. On exit unset
the scope variable and use `__openasr-backend-plugin clear-qualification
--scope <scope>` in that home. Check `backend status` for no saved activation.
This diagnostic is not a release qualification or permission to activate.

## Host and plugin compatibility

Schema 4 requires a matching host fingerprint and `ggml_host_surface_sha256`.
Rebuild modules once when migrating from schema 3. Keep `ggml_revision` and
`ggml_headers_sha256` as provenance for older catalog readers; the revision is
not a v4 compatibility key. For Git-free snapshots, provide the original ggml
commit via `OPENASR_GGML_REVISION_OVERRIDE` (40 lowercase hex digits).
For source Docker builds, export it as shown in `compose.yaml` and use
`--build-arg OPENASR_GGML_REVISION_OVERRIDE` with direct `docker build`.
The Windows shared plugin builder checks `SCREENED_SURFACE` before CMake.
The digest uses raw file bytes. For manual host and plugin builds, use a fresh
`git -c core.autocrlf=false clone --recurse-submodules <url>` so Git preserves
LF in the ggml submodule, as in CI. Changing the setting after checkout does
not rewrite existing CRLF files. Do not change the pin to bypass a checkout
mismatch; review shared target selection before approving a new surface.

The surface covers the ggml build roots, including GPU sources and build rules.
Only known local CPU, Metal and disabled ET source extensions are excluded.
`ggml-cpu-impl.h` is shared and remains hashed. Other private CPU includes
from the retained non-CPU tree fail the build. The native build cache still
tracks every source, including excluded kernels.

Activation binds provider, SM/gfx targets, minimum driver,
plugin bytes, and vendor-tree bytes. A matching ABI string is necessary but is
not sufficient: installation rehashes every declared file and activation
probes the real exported backend API before committing the selected provider.
Prepared or published-inert bytes are not executable providers: ordinary Auto
and explicit runtime selection are Activated-only.

The local `__openasr-backend-plugin import <provider> <path>` protocol accepts
CUDA, HIP and Vulkan. It verifies the same signed catalog and complete file
identities as network installation; local import never makes an inert pack
eligible for product execution. If no host-compatible pack for the provider
is approved, import returns `qualification_required` before reading the local
source, unpacking a runtime, or probing a driver. Otherwise CUDA discovers
the live target through the Windows driver before choosing a target-specific
vendor runtime. HIP requires one common signed discovery runtime across its
compatible targets. Approval still has to match the actual device and driver.

Desktop uses `__openasr-backend-plugin uninstall <provider>` with `cuda`,
`hip` or `vulkan`. The host refuses to remove a provider selected as the
active backend or saved as the Vulkan fallback.

Historical whole, statically linked GPU sidecars are a legacy rollback format,
not an alternative build or runtime switch. Current neutral hosts reject them,
and legacy-static hosts must never load an optional provider pack.

This document records the standalone build recipes and historical local
validation results on an RX 9060 XT (gfx1200, RDNA4) device. Those measurements
do not qualify the current release bytes.

> The SDK paths below are examples; adjust for your install.
> Use a **short build directory** (`E:\vk`, `E:\hip`) — the deep
> `vulkan-shaders-gen` / HIP template-instance paths trip `MAX_PATH` (C1083)
> under a normal nested target dir.

## Windows AMD Vulkan verification cache

A successful local differential trial can leave one optional
`vulkan-check.dpapi` file under the OpenASR home. The AMD driver generates
the archive inside an otherwise disposable worker profile. AMD Vulkan
profile variables use an ordinary drive path only if it resolves to the
same canonical scratch directory. The worker's working directory and
communication files retain their canonical paths. Only one regular
`.parc` file with a 32-hex-digit stem and at most 4 MiB is eligible.
The snapshot contains driver data and a device fingerprint. Windows DPAPI
protects it for the current user. No profile or recording is copied.

A valid receipt still takes the existing device-confirmation path.
When a new measurement is needed, the backend store lock serializes cache
use. The target, driver, artifact and model digest must match. Before
seeding a fresh profile, a separate empty worker confirms the physical
device. Cache use never authorizes a backend or skips the CPU comparison.
The snapshot is consumed before use and replaced only after a successful
trial. An unreadable or incompatible snapshot leaves the worker cold.
Driver errors fail verification as usual. Crash recovery always runs cold.

For a regression check, run a locally approved trial in an isolated home.
Repeat with the same verified inputs and only the snapshot carried over
to a fresh home without the old receipt. Compare first and warm timings
separately from whole-command time. Repeat with a damaged snapshot and
verify that it behaves like a cold trial. Do not clear user driver caches.

## Vulkan provider (`ggml-vulkan.dll`)

This cross-vendor optional provider (AMD / NVIDIA / Intel) is not a bundled
rescue path. Its signed pack carries the required Vulkan loader runtime and
may enter a CPU-neutral host only after catalog activation. Build it with the
**VS generator** (MSVC is fine for Vulkan):

```
cmake -G "Visual Studio 17 2022" -A x64 ^
  -S <repo>\crates\openasr-core\third_party\openasr-ggml -B E:\vk ^
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_VULKAN=ON ^
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF ^
  -DVulkan_INCLUDE_DIR="C:\VulkanSDK\1.4.350.0\Include" ^
  -DVulkan_LIBRARY="C:\VulkanSDK\1.4.350.0\Lib\vulkan-1.lib"
cmake --build E:\vk --config Release --target ggml-vulkan
```

The build fetches pinned Shaderc, glslang, SPIRV-Tools and SPIRV-Headers sources
according to `src/ggml-vulkan/cmake/shaderc/sources.json` and verifies their
SHA-256 hashes. This is a build-time dependency; shader compilation does not
download anything at runtime.

Artifact: `E:\vk\bin\Release\ggml-vulkan.dll`. coopmat1 / integer-dot / bf16 are
compiled from embedded GLSL by the bundled Shaderc at runtime — there are no perf
`-D` flags.

## HIP plugin (`ggml-hip.dll`, all-AMD)

During activation, the host verifies the plugin and native libraries before
and after locking the load images. Each pass can hash independent HIP files
on up to four workers. A caller already on a Rayon worker, a single available
CPU, or a failed pool allocation uses serial checks. Both passes read the
files again. Installation and repair still verify the full extracted tree.

Must use **Ninja with ROCm clang as the C/CXX compiler** — the VS generator
cannot work because `ggml-hip/CMakeLists.txt` forces `CXX_IS_HIPCC=TRUE` on
Windows (the `.cu` files compile as CXX in `-x hip` mode), and the VS generator
binds CXX to MSVC `cl.exe`. `vcvars64` is still required: ROCm clang delegates
the final link to MSVC `link.exe`.

On ROCm 7.1 **no SDK shim is needed** — the import libs (`lib\amdhip64.lib`,
`rocblas.lib`, `libhipblas.dll.a`) and cmake config packages
(`lib\cmake\{hip,hipblas,rocblas}\`) ship with the SDK, so
`find_package(hip/hipblas/rocblas)` resolves natively. `ROCM_PATH` must be set
(only `HIP_PATH` is set by the installer).

```
call "...\VC\Auxiliary\Build\vcvars64.bat"
set "ROCM_PATH=C:\Program Files\AMD\ROCm\7.1"
set "HIP_PATH=C:\Program Files\AMD\ROCm\7.1"
:: ninja on PATH

cmake -G Ninja ^
  -S <repo>\crates\openasr-core\third_party\openasr-ggml -B E:\hip ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER="C:/Program Files/AMD/ROCm/7.1/bin/clang.exe" ^
  -DCMAKE_CXX_COMPILER="C:/Program Files/AMD/ROCm/7.1/bin/clang++.exe" ^
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF ^
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF ^
  -DGGML_HIP=ON -DCMAKE_HIP_PLATFORM=amd ^
  -DGPU_TARGETS=gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201 ^
  -DROCM_PATH="C:/Program Files/AMD/ROCm/7.1" -DCMAKE_PREFIX_PATH="C:/Program Files/AMD/ROCm/7.1" ^
  -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF ^
  -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_HIP_MMQ_MFMA=ON -DGGML_CUDA_FORCE_MMQ=OFF ^
  -DGGML_HIP_NO_VMM=ON -DGGML_HIP_EXPORT_METRICS=OFF
cmake --build E:\hip --target ggml-hip -j
```

(Use `-DGPU_TARGETS=gfx1200` alone for a fast local-only build.) Artifact:
`E:\hip\bin\ggml-hip.dll` (~73 MB). `GPU_TARGETS` is the right knob (not
`AMDGPU_TARGETS`, which is deprecated; not `CMAKE_HIP_ARCHITECTURES`, which is
only read on the Linux `enable_language(HIP)` path).

The release job uses the [shared plugin builder](#shared-windows-x64-release-plugins)
to select the device code for each translation unit before compilation.

**`GGML_HIP_ROCWMMA_FATTN=OFF` is load-bearing.** OFF keeps the native MMA-F16
flash-attn path that the vendored naive-masked-attention workaround (pinned to
ggml commit `643b5659`) targets; ON would divert to the slower `fattn-wmma-f16`
kernel (needs rocwmma 2.0+) and re-expose the wide-GQA correctness bug. Do not
bump the vendored ggml without re-validating the workaround.

### Satellite DLLs (clean-machine distribution)

`ggml-hip.dll` imports the versioned HIP runtime, hipBLAS, and rocBLAS DLLs.
The shipped pack declares those files plus the complete rocBLAS Tensile
library tree in the signed catalog. The installer stores the vendor tree by
content hash and the loader uses an absolute plugin path with restricted DLL
search rooted at that verified tree. It does not depend on the process `PATH`.

Application downloads normally do not create a `Zone.Identifier` stream.
Installation may detect and report one; it may remove it only from an
individually verified file when a Windows loading test proves it is necessary.
Recursive, unconditional MOTW removal is not part of the trust model.

## CUDA plugin (`ggml-cuda.dll`, NVIDIA)

On Windows, the `cuda` Cargo feature stages `ggml-cuda.dll` as a separate
optional provider pack for the CPU-neutral host. The
`legacy-windows-static-sidecar` feature names the historical rollback format;
it is rejected from normal neutral-host release and activation paths. The
release workflow extracts the DLL, stages the CUDA runtime/cuBLAS vendor tree
separately and binds the signed DLL and vendor archive to each CUDA target.
Other platforms retain their platform-specific distribution topology.

For a local Windows host+plugin build, use the CLI crate and select the GPU
targets explicitly when validating one machine:

```text
set OPENASR_CUDA_GPU_TARGETS=86
cargo build -p openasr-cli --release --features cuda
```

For a single-target diagnostic that builds just the module, run

```text
set OPENASR_CUDA_GPU_TARGETS=86
cargo build -p openasr-plugin-build --release --features release-plugin,cuda
```

The resulting optional module is staged under
`target\release\openasr-backend-packs\cuda\ggml-cuda.dll`; the application
directory contains only the CPU-neutral host and its CPU modules.

The default arch list is `75;80;86;89;90` -- sm_75 (Turing: RTX 20xx, GTX 16xx,
T4, 2080 Ti) through sm_90 (Hopper). That is also this build's **hardware
floor**: CUDA 13 removed device-code generation for Volta/Pascal/Maxwell
(sm_70 and below) outright, so a default `cuda`-feature binary does not target
those cards. Supporting them needs a separate CUDA 12 toolchain build leg,
which is tracked but not shipped yet. Override the list with
`OPENASR_CUDA_GPU_TARGETS` for a narrower, wider, or newer set (e.g. add `120`
for Blackwell on a CUDA 12.8+ toolchain).

Users on pre-Turing NVIDIA hardware (Pascal/Volta and older) may use an
Activated Vulkan provider when a compatible signed pack and driver are
available. This is not a bundled fallback and has not been separately verified
against that specific old hardware.

## Shared Windows x64 release plugins

The release matrix lists logical device targets so qualification and manual
single-target diagnostics can still select each one. The full workflow groups
those rows into a single CUDA build and a single HIP build. It signs each DLL
once, builds one vendor archive per provider, then emits six CUDA and fourteen
HIP catalog entries. Each entry retains one exact target, driver requirement,
backend ID and independent qualification manifest. The generic Vulkan build
is unchanged. Sharing a file or digest grants no activation on another GPU.

Use the existing MSVC v143 build environment with Ninja, Python 3.11+
and the pinned ggml submodule. Choose CUDA 12.8.1 (nvcc 12.8.93) with `CUDA_PATH`
or AMD HIP SDK 26.Q1 with `HIP_PATH` and its `bin` on PATH.
Run from a clean checkout. Without `--build` the tool prints the physical
targets and requires neither SDK. Each build needs a new output directory.

```powershell
python tooling/release-manifest/windows_shared_plugin.py cuda --build C:\oa\cuda-test
python tooling/release-manifest/windows_shared_plugin.py hip --build C:\oa\hip-test
```

Each command builds one DLL under `x86_64-pc-windows-msvc/release/openasr-backend-packs/<provider>`
in that directory. The CUDA build emits compressed native images for
75, 80, 90 and 120. The 80 image also serves 86 and 89.
There is no PTX fallback. Test with the matching 12.8 runtime.

HIP uses generic RDNA 2 and RDNA 4 code. For the middle generation, the
compiler launcher selects one generic target for common translation units
and eight specific targets for units with device or dispatch differences.
Keep both `mm.cu` and `ggml-cuda.cu` in the latter group: matrix dispatch
and graph dispatch now live in separate files.
The launcher removes unused targets before compilation and records its
choices in `translation-units/`. Review that split again after ggml updates.

A local build checks the requested layout and produces a file digest. It
does not sign or qualify a device. Inspect the linked device images and
compare the installed plugin with the exact-target build on each physical
GPU, checking native execution, transcripts, memory and speed. Use the
Release binaries diagnostic target `x86_64-pc-windows-msvc-cuda-shared-plugin`
or `x86_64-pc-windows-msvc-hip-shared-plugin` to reproduce a shared build.

### Matched CUDA control on Windows

For an RTX 3060, run the shared CUDA command above and build its single-target
control in a separate empty path with the same checkout and CUDA 12.8.1 SDK.

```powershell
python tooling/release-manifest/windows_shared_plugin.py cuda --cuda-control 86 --build C:\oa\cuda-86
```

The control selects one target from the checked plugin matrix. Both builds
use native images, size compression and the same manifest checks. Use the
same runtime, neutral host, weights and audio. Disable PTX JIT and alternate
which plugin runs first. Measure the first request and reuse separately.

In the [diagnostic build](https://github.com/QuintinShaw/openasr/actions/runs/49128243468)
the shared DLL was 118,273,536 bytes and the sm_86 control was 40,444,928 bytes.
On one Windows 11 RTX 3060 (12 GB, driver 610.47), four paired runs per case
used the 11-second JFK clip. Each reuse run measured three requests after one
warmup. The table compares median request RTF for shared versus dedicated.
Positive values mean slower transcription.

| Model | First request | Reuse |
| --- | ---: | ---: |
| Whisper Tiny Q4 | +2.38% | -6.30% |
| Cohere Transcribe 2 Q4 | +2.24% | +3.60% |
| Cohere Transcribe 2 Nano Q4 | +5.74% | +2.34% |
| Cohere Transcribe 2 Nano Q8 | +5.35% | +2.23% |

All 64 GPU receipts showed CUDA computation and matched the normalized
reference. Both Nano first requests exceeded the 5% review threshold
by a small margin (108 ms and 105 ms extra time, respectively). These
unsigned diagnostics leave release qualification and activation unchanged.

## Validation boundary

Signed provider entries start uncertified for general hardware; from Core
`0.2.3` onward, formal releases publish verified Windows provider entries in
`local-trial` state so users can opt in to local device verification, while
general automatic activation still requires release-bound qualification receipts
and a backend-scoped catalog epoch update. See [RELEASING.md](../RELEASING.md)
and [`tooling/release-manifest/README.md`](../tooling/release-manifest/README.md).

The Windows release gate builds and packages all three optional providers, and
hardware claims remain provider- and exact-target-specific. A machine without
the matching hardware may prove only build/package/catalog/loader structure; it
must not report inference, placement, or token correctness as passed. Historical
host measurements below preserve tuning context only and cannot activate a
current release.

### Historical RX 9060 XT / gfx1200 measurement

The following measurement predates the current release identity. It guards the
HIP tuning choices, but it does not replace a current release-SHA hardware run.

Both plugins were staged into `OPENASR_HOME/backends/<vendor>/<ver>/` and loaded
by the engine (`openasr doctor`): the Vulkan and ROCm devices enumerate and
`init_best` ranks the GPU above CPU. HIP transcription output is **byte-identical
to CPU** (deterministic correctness gate — validates the RDNA4 flash-attn path).

`openasr transcribe --benchmark` (moonshine-tiny, 59.4 s of audio, identical 1608-char
output across all three):

| Backend | elapsed | real-time factor | vs CPU |
| --- | --- | --- | --- |
| CPU | 95.2 s | 1.60 | 1.0× |
| HIP (ROCm0) | 33.8 s | 0.57 | 2.82× |
| Vulkan0 | 35.2 s | 0.59 | 2.71× |

On this small encoder-decoder model HIP ≈ Vulkan; HIP's larger advantage shows
on the LLM matmuls (translation/large-ASR), where prefill throughput diverges.
