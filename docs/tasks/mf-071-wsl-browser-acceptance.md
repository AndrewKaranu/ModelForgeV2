# #71 — Isolated WSL browser acceptance

Scope: one Mac controller, one saved `wsl-test` identity, one pinned Llama 3.2 1B QLoRA recipe. Local SFT was disabled on the controller. This was an opt-in preview with an operator-provisioned grant for the exact attempt, not unattended SSH provisioning or a default release feature.

- Chromium submitted run `18c2aa1fdd27472198960b4c235f8549` for `wsl-test`; the only attempt was `9d38fd7efe4e4d1ca9670a2fe1455919`.
- The controller's SSH forward was absent from 2026-12-17 02:09:44 to 02:09:52 UTC. The WSL journal recorded steps 3–18 inside that interval. The worker's start record and the saved enrollment were unchanged after reconnect. The attempt reached step 30 and the controller reported `succeeded` with no active worker.
- Chromium downloaded the adapter ZIP. Its SHA-256 was `d090e96ac79cca4ff27a8c7881a4041cfe0cc2667f671509740f11424b434a3f`. The copy used for offline reload matched that hash. A fresh process using the matched worker runtime and offline model cache passed `clean_reload_generate` with the published prompt and output hashes.

The proof covers training during interruption and collection after reconnect, not general host compatibility, unattended grant provisioning, or partial-file upload resumption. Artifact collection over the nested SSH connection was slower than training; the controller used bounded whole-file transfers.
