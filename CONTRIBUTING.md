# Contributing

## License

FastPII is licensed under the terms in [LICENSE](LICENSE). By contributing to the project, you agree to the license and copyright terms therein and release your contribution under these terms.

## Sign your work

Please include a sign-off line at the end of every commit message. Your
signature certifies that you wrote the patch or otherwise have the right to
contribute it under the project license, as stated in the Developer Certificate
of Origin ([developercertificate.org](https://developercertificate.org/)):

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
660 York Street, Suite 102,
San Francisco, CA 94110 USA

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

Add a sign-off line to every git commit message using your known identity
(anonymous contributions are not accepted):

    Signed-off-by: Jane Doe <jane.doe@example.com>

With `user.name` and `user.email` configured in Git, `git commit -s` adds this
line automatically.

## Development workflow

Start with [architecture](docs/ARCHITECTURE.md) and [API](docs/API.md). This
project targets one model architecture; changes that broaden the model contract
need an explicit design and validation.

1. Describe the affected behavior and owning module.
2. Check callers, external data formats, threading and checkpoint policy.
3. Make the smallest coherent change. Keep refactoring, numerical changes and new features separate.
4. Run the relevant checks (`scripts/run_checks.sh` and `tests/integration/`). Record the commands,
   model/version, results and any checks not run.
5. Review the diff for unrelated files, stale comments, redundant checks and unused abstractions.

## Build and tests

```sh
./scripts/run_checks.sh portable      # parser and decoder; no weights
./scripts/run_checks.sh model checkpoints/origin
./scripts/run_checks.sh bench checkpoints/origin
```

The portable tier also works with the explicit CMake commands behind the script:

```sh
cmake -S . -B build-portable -DPII_BUILD_ENGINE=OFF -DPII_BUILD_SERVER=OFF
cmake --build build-portable -j 2
ctest --test-dir build-portable --output-on-failure
```

The model and performance tiers need the supported x86 ISA, a compatible
checkpoint, and an otherwise idle benchmark resource. See `scripts/run_checks.sh`
and `tests/integration/` for the full set of checks.

Changes to dependencies must update their pinned revisions and notices and use a
fresh build directory. Contributions are licensed under Apache-2.0; preserve
existing upstream attribution for third-party code.
