# MF-008a Real GPU smoke evidence

Status: Evidence recorded for review. [ModelForgeV2 #16](https://github.com/AndrewKaranu/ModelForgeV2/issues/16)

Head `c0c0bfa8a88e55f41b656caed275707fbf1059b7`. Branch `mf008a-gpu-evidence`. Documentation only; no code changed.

## Environment

- Hermes ran the session on Windows with Ubuntu under WSL2 and an RTX 3070 Ti.
- The app was started with `modelforge start` at the exact head above.
- The model was the pinned Llama 3.2 1B QLoRA recipe, run offline.
- The run started at 2026-12-07T11:04:03Z and finished at 11:08:21Z, about 4 min 18 s of wall time.
- The harness script SHA-256 is `8de4f1d80ca2b4a7ea7382664c1394c8732b7b5091673ea0305f1fb373663bfe`.

## What ran

Four datasets were imported through the browser page. Every row was accepted.

| Dataset | Rows | Dataset ID | Version ID |
| --- | --- | --- | --- |
| train | 96 | `e60e1a8da3134932887232197b488bd0` | `e464e0cec56f46e4a4ab959221679a95` |
| validation | 16 | `74e26647fef8484ba47030358a1a45a3` | `22cd9b7873964bd3bc59e156585b7d5e` |
| test (original wording) | 32 | `b30fe241fa524c1eacd5f41a9b876865` | `c84ab95456db42a2a5bf9fe91c85ee5b` |
| holdout (new wording) | 32 | `9ecbd6b56c264178b6d34e3fbc1e7756` | `c40cb047c13040d5bec19e701b0da8cc` |

There were five jobs: one training run and four scorer v2 evaluations (report schema 2). All five succeeded on the first attempt. No worker was still active afterward, and the page logged no errors.

| Run | ID | Duration |
| --- | --- | --- |
| training (adapter) | `884a4a6a0013460bb480e45091e9ccb1` | 68 s |
| base, test | `52b132fa8ccb4fdf924e778772087b79` | 31 s |
| base, holdout | `ea5637940c504f3bb84dbfb71be74398` | 34 s |
| adapter, test | `2ebd88e48ef544c3b975bbbc6e6be55a` | 24 s |
| adapter, holdout | `0c2fc93ed7574bc38de6083530edeb3d` | 24 s |

Training details:

- The review step showed no changed settings, and training used only the recipe defaults.
- Training ran 30 steps. Final training loss was 2.69e-4.
- Validation loss was 1.28e-2 at step 10, 6.75e-4 at step 20 and 5.26e-4 at step 30.
- The published training artifact has SHA-256 `661f3653fe11e6d4c5d2a5e5cee278591025eeccb2d341f3b1c6a816f4aaaf9b` (5,642 bytes).

## Scores

For each suite, the base and adapter reports share one protocol fingerprint. The adapter's training data has zero overlap with either suite. The API reports each pair as comparable, and the comparison page shows the API's counts.

| Suite (protocol SHA-256 prefix) | Base correct | Adapter correct | JSON | Tool call | Text |
| --- | --- | --- | --- | --- | --- |
| test, original wording (`e54fae29…`) | 2/32 | 32/32 | 2→12 of 12 | 0→10 of 10 | 0→10 of 10 |
| holdout, new wording (`d4168b1d…`) | 0/32 | 13/32 | 0→2 of 12 | 0→9 of 10 | 0→2 of 10 |

- On test, the base model had 13 unparsed and 5 truncated outputs. On holdout, it had 9 unparsed and 3 truncated. The adapter had none on either suite.
- Changes on test: 30 fixed and 2 still correct. Changes on holdout: 13 fixed and 19 still wrong. Neither suite had a regression.

## Export and reload

- The native download produced `modelforge-884a4a6a0013460bb480e45091e9ccb1.zip`: 62,341,683 bytes, SHA-256 `2832e9f82d2ab62bd1e6dc4737864e5f47cb4627fa82864034453ffee7b0d6c8`. The download took 18 s.
- Header discrepancy:
  - The harness's browser-download check recorded a failure. It saw no size or SHA-256 headers, both values were null, and the harness stopped there.
  - Hermes then separately verified that the natively downloaded ZIP matches both controller headers, size and SHA-256.
  - The run record still holds the failed harness check. Only Hermes's separate check confirms the headers.
- Remote transfer:
  - The first transport script corrupted its scratch copy of the ZIP, and that copy was thrown away.
  - The second transfer sent the file as binary stdin. Its checksum matched the published ZIP hash.
- Reload in a fresh process, offline, using the transferred ZIP: `check_export` passed.
  - Prompt SHA-256: `585a39b5f4f8842a40462759c575402bb63d590d5d77a56e1d9b30779720acf2`
  - Output SHA-256: `97e57dce0a9a42a52420570b2b6c191a87710dc7d1e079c5cab1b66455b85908`
  - Both hashes were checked independently against the ZIP's publication record and matched.

## Not shown by this evidence

- **Integrated experiment UI:** the datasets, training run and evaluations were driven separately, not through one experiment flow.
- **Split feature on GPU:** the four datasets were imported as separate pre-split files, so dataset splits from #63 were not used.
- **GPU interruption or recovery:** not tested.
- **Generalization:** this is one seed and one small suite per wording. The new-wording result (13/32) does not establish generalization.
- **User acceptance:** none was recorded.
- **Harness header check:** it needs a fix to read the controller's size and SHA-256 headers, for example by exposing them to the browser or reading them outside it. After that, a rerun can record the check as passing.

Raw outputs, weights and transfer logs are not included.
