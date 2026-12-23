# Security

Please do not report security problems in public issues or pull requests.

Report them privately through GitHub:
[open a private report](https://github.com/tier4/e2e-devkit/security/advisories/new). Only the
maintainers can see it. Include the version or commit, the steps to reproduce the problem, and what
an attacker could do.

Fixes are made on `dev` and in the next release.

Job configurations name Python factories (`module:callable`) that the devkit imports and runs. Treat
a configuration from someone else as code, and read it before you run it.

If you find private data in this repository, such as a person's image or an internal path, report it
the same way.
