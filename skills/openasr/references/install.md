# Install the OpenASR CLI

The Skill and the CLI are installed separately. Use the distribution channel
the user selected. On Apple Silicon macOS and supported Linux systems the
Homebrew formula is `quintinshaw/tap/openasr` (`brew install` for a new
installation, `brew upgrade` for an existing one). Platform archives and
checksum instructions are on the [core releases page](https://github.com/QuintinShaw/openasr/releases).
On Windows use the CLI archive for the machine's architecture. On Intel macOS
use the macOS x86_64 archive.

Check that the chosen release actually provides `openasr skill`. For a
source build, use the checkout containing the command, initialize its ggml
submodule (`git submodule update --init --recursive`), then
`cargo install --locked --path crates/openasr-cli` from that checkout.
After installation, resolve and probe the executable again in the agent's
shell. An older Cargo or package-manager binary can still come first on PATH.
