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
