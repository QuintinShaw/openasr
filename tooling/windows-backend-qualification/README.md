# Windows backend qualification cell producer

## Local verification on a volunteer device

For an Intel Arc B390, use the Windows x64 neutral CLI with a matching
signed catalog that permits a local trial. Core 0.2.2 cannot run this check.
Start with a compatible public ASR model installed. No personal recording
is needed. The following PowerShell commands refresh the catalog and show
the download size without installing a plugin.

```powershell
openasr --version
openasr backend status --json
$plan = openasr backend plan vulkan --refresh --json | ConvertFrom-Json
$plan | Select-Object readiness, blocked_reason, local_trial_allowed, required_download_size_bytes
```

Stop on any failure or missing plan. Only after reviewing the download and
agreeing to the bundled offline check, run the following in the same shell.

```powershell
if (!$plan.plan_id -or !$plan.local_trial_allowed) { throw "No eligible local trial" }
$result = openasr backend install vulkan --plan-id $plan.plan_id --allow-local-verification --json | ConvertFrom-Json
$result | Select-Object event, code, local_verified, local_check | ConvertTo-Json -Depth 5
```

This leaves the saved backend unchanged. Share only the filtered result,
CLI version, GPU model and driver version. A local check can reuse previous
measurements for the same model, device, driver and plugin. It cannot grant
official qualification. To switch deliberately, review a fresh plan and add
`--enable` to its install command. Check a new process and a real transcription
before reporting that the application used the GPU.

## Official qualification

This runner executes one exact `(family, model, quant, provider, target,
backend_id)` cell inside an already prepared open-core qualification scope. It
derives provider identity from the projected matrix, compares GPU cold/warm
process rows against CPU family-oracle traces, and delegates evidence binding to
`gpu_correctness_gate.py bind-cell`.

This runner cannot install, activate, sign, or deploy a provider. For each cell
it writes four receipts and four traces (two token traces and two full-logits
traces). Dolphin also requires the CPU token trace, CPU logits and paired
reference for each mode, making ten trace files. A trusted workflow must
attest the exact outputs before catalog activation can consume them.

Run with PowerShell 7 and Python 3. `OPENASR_HOME` and the qualification scope
must identify an isolated home already prepared by the native CLI. The runner
discovers the actual device through a native request, then uses `qualify-family`
for cold and warm requests in one process. It binds both against independent
CPU oracles, explicitly requesting full CPU logits so their strict token traces
contain every selection's top-k evidence. Outside Dolphin, CPU logits stay in
the raw folder.
The projected graph mode and evidence revision come from the
shared runtime inventory; they do not authorize capture or product activation.

Local runs retain diagnostics in a unique `raw-*` child of the output directory.
The qualification workflow puts that scratch directory under the runner's
temporary directory to avoid uploading duplicate logits. The hardware audit
and every trace used by the verifier remain in the attested output directory.
