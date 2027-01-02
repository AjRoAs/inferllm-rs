# Instructions for agents

inferllm-rs runs language models (GGUF files and Hugging Face directories) on forja-rs, which must be checked
out at `../forja-rs`.

The engine is in `crates/inferllm-base` (tokenizers), `-template`, `-grammar`, `-sampling`, `-model` (architectures, weights,
quantization) and `-generate` (batches, conversations, diffusion). `crates/inferllm-core` only puts them together: it has
no code, and what is new and public has to be added there too if it is not inside a module that it already gives.
`crates/inferllm-server` is the server; `crates/inferllm-translate`, the translation and its command, with its own README,
docs and scripts; `crates/inferllm-decide`, decisions with probabilities; `crates/spm`, SentencePiece; the package at the root, the command line. `README.md` says which depends on
which. `speak-rs` and `view-rs` depend on `inferllm-core` by path: check that they still build after changing its API.

## Rules

1. **Only what is specific to language models lives here:** architectures, tokenizers, chat templates, sampling,
   the server. Kernels, weight readers, quantizers and generic layers belong in forja: look there first.
2. **An error, not bad text.** Whatever a model file or a request asks for and is not supported must fail.
3. **Compare with a reference** (llama.cpp or transformers). Never loosen a tolerance to pass: find the cause.
4. **Model files, templates and requests are untrusted.** Keep the budgets and depth limits of `crates/inferllm-template/src/jinja.rs` and
   the size limits of `crates/inferllm-server/src/http.rs`.
5. **No new dependencies** without asking.

Code, comments and commit messages are in English. `README.md` and `docs/` are in Spanish.
The first lines of each file in `src/`, `crates/*/src/`, `tests/` and `scripts/` say what it is for.

## Build and test

```sh
cargo check --all-targets                          # first, always
cargo clippy --all-targets                         # no warnings
cargo test --profile quick --test small_models     # one file
cargo test --profile quick                         # everything that needs no download
```

- `FORJA_TEST_DEVICE` picks the device of the tests (`cpu` by default, `cuda:0`...).
- Those of `crates/inferllm-translate` run on every device that is visible: `TRANSLATE_RS_TEST_DEVICES=cpu` chooses.
- Tests with real models are ignored by default: `INFERLLM_MODELS=DIR cargo test --release -- --ignored`.
  `tests/hugging_face_tokenizer.rs` needs its own variables, given in its first lines.
- Never measure speed with `quick`: use `--release`.
- `tests/data` is written by `scripts/gen_*.py`. Change the script, not the data.
- `crates/inferllm-model/assets/dory.ptx` is written by `scripts/build_ptx.py`, which needs NVRTC 12, after any change in `crates/inferllm-model/src/dory/kernels.c`.
  That file is also compiled as OpenCL C: test it on `opencl:0` too.

## Traps

- **Errors about missing items in `forja::`** mean that `../forja-rs` is behind. Check `git status` there and tell
  the user; do not work around it here, nor pull or discard changes in that checkout.
- **Do not run `cargo fmt`,** here or in forja: most files were not written with it, and it hides the real change.
  Follow the style of each file.

## Before finishing

1. Run check, clippy and the tests of what changed. Say what was not run.
2. Update what the change makes false in `README.md`, including «Límites». Measurements go in `docs/RESULTADOS.md`.
   Routes, options and errors of the server go in `docs/API.md`, and those of the command line in `docs/CLI.md`.
3. Commit or push only when asked, and only your own files.
