# Windows backend qualification cell producer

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
