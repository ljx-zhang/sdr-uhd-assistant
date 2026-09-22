# Third-party notices

## Ettus Research UHD documentation snapshot

The directory `data/uhd-4.5.0.0/snapshot/` contains a pinned snapshot of UHD documentation and associated repository metadata.

- Upstream project: https://github.com/EttusResearch/uhd
- Pinned commit: `aaa92a16738a6bc2a7c76a4aadb2f0af573d4a38`
- Archived manual version: `4.5.0.0-2-gaaa92a167`
- Upstream documentation license notice: GNU General Public License, version 3 or later

The upstream license notice is preserved as `snapshot/host-LICENSE`, and the full repository license copy is preserved as `snapshot/LICENSE.md`. The file inventory and SHA256 checksums are stored in `snapshot-manifest.json`.

The MIT license at the repository root applies to the original project code and does not replace or modify the license of these third-party files.

## Optional embedding model

The project can download `intfloat/multilingual-e5-small` at the pinned revision recorded in `config/models.json`. Model weights are not committed to this repository. The model card declares the model license as MIT.

## Optional generation model

The recommended local generator is `Qwen/Qwen3-4B-GGUF`, using the pinned revision and Q4_K_M filename recorded in `config/generation.json`. Model weights are not committed to this repository. The model repository declares the model license as Apache-2.0.

## Optional inference runtime

The Windows Vulkan binary distribution of `llama.cpp` is downloaded from its pinned GitHub release and verified against the SHA256 recorded in `config/generation.json`. Runtime binaries are not committed to this repository. `llama.cpp` is distributed under the MIT License; the downloaded archive also contains notices for its bundled runtime dependencies.
