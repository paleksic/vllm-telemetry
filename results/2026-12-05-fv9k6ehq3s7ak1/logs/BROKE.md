# BROKE

## 2026-12-05T16:43:14Z git commit: no author identity
Command: git commit -am "runtime.env: point vllm paths at the image"
Error: "Author identity unknown ... fatal: unable to auto-detect email address (got 'root@273d87b0b5c8.(none)')"
Versions: git version 2.43.0, repo at af865c5.
Fix: repository-local git config user.name and user.email, copied from the author of the existing commits.

## 2026-12-05T16:43:29Z install.sh is not executable
Command: serving/install.sh --dcgm --setup-dir results/2026-12-05-fv9k6ehq3s7ak1/setup --nccl-tests (the README's form)
Error: "/bin/bash: line 1: serving/install.sh: Permission denied"
Versions: GNU bash, version 5.2.21(1)-release (x86_64-pc-linux-gnu), repo at 8f63884; file mode in git 100644.
Fix: run it as "bash serving/install.sh ..." (the file mode is not changed).

## 2026-12-05T17:11:50Z c-dp4-ep: raw files larger than GitHub accepts
Not an error message yet: seen during the run, before the first results push. system/host.csv was 885082005 bytes at 17:11Z; GitHub blocks files over 100 MiB (https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
Versions: git version 2.43.0, repo at 8f63884.
Fix: before git add, every file over 95 MB in a run folder is compressed with "gzip -k" to <file>.gz (lossless; the original stays on the pod) and only the .gz is committed; the original is listed in .git/info/exclude (local, not tracked). Restore with "gunzip <file>.gz".

## 2026-12-05T19:14:46Z ctx-1m: filler calibration overshoots the model's context limit (run not VALID)
Command: bench/run/run.py --config ~/rad/ctx-1m.toml (a-tp4 with --max-model-len 1048576, filler, 1 client, target_prompt_tokens 1048320)
Error: "calibration request REQ-900001 failed: HTTP 400 ... This model's maximum context length is 1048576 tokens. However, your prompt contains 1153148 input tokens" (runs.log: "RunError: load exited with 1; see logs/load.log")
Cause: calibrate() in bench/run/load.py first adds one filler word per missing token (31 tokens at 0 words, so 1048289 words); that made 1153148 tokens.
Versions: vllm 0.1.dev26393+gf247de72b, repo at 516cae9.
Fix: no code change. Rerun with a target whose first guess stays under the limit (ctx-950k, target_prompt_tokens 950000).

Note added later: ctx-950k was prepared but not run; its place in the queue went to d-dp4-preempt.
