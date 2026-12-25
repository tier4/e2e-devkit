# Contributing

Bug reports, documentation fixes and code are all welcome. Everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md).

- **Bug or question:** open an issue.
- **Security problem:** do not open an issue; follow [SECURITY.md](SECURITY.md).
- **New feature, metric or interface:** open an issue first, so that we can agree on whether it
  belongs in the devkit before you build it.
- **Small fix:** open a pull request directly.

## Set up

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tier4/e2e-devkit.git
cd e2e-devkit
uv sync --locked --all-extras
uv run --no-sync pytest -q -m "not data and not gpu"
```

Without a GPU, a CPU-only PyTorch saves several gigabytes:

```bash
uv sync --locked --no-group torch-default --group ci-cpu --all-extras
```

You do not need recordings: the tests above generate their own scenes. Tests marked `data` use the
recording that [CI downloads](docs/ci.md#test-data-and-gpu-coverage), and tests marked `gpu` use CUDA;
both skip without them.

## Make a change

[AGENTS.md](AGENTS.md) has the rules for the code, for people as well as coding agents: where code
goes, conventions, tests, and the commands to run. Read "Where code goes" before you add a file.

[Performance](docs/performance.md) applies when your code runs per case, plan or step.

## Open a pull request

- Branch from `dev` and open the pull request against `dev`. `main` holds only releases.
- Change one thing per pull request.
- Title it as the commits are titled: `fix(data): ...`, `feat(sim): ...`, `docs: ...`. Add `!` for a
  breaking change, as in `feat(sim)!: ...`.
- If users will notice the change, add a line to [CHANGELOG.md](CHANGELOG.md) under "Unreleased".
- Say what changed, why, and how you checked it. List anything you could not run, such as GPU tests.
- If a metric or simulator result can change, show the values before and after on public or generated
  data. Never post results from private data, not even a score difference.
- The `ci` check must pass. [CI and releases](docs/ci.md) explains what it runs.

You are responsible for everything you submit, including code written with an AI tool: read it, run
it, and be ready to explain it.

This repository is public. Never post recordings, camera images, maps or results that you may not
publish. [AGENTS.md](AGENTS.md#public-repository-keep-private-data-out) lists what to keep out.

## Licence

Contributions are accepted under the [Apache License 2.0](LICENSE), the licence of this repository.
If you add code from elsewhere, record its origin and licence in [VENDOR.md](VENDOR.md).
