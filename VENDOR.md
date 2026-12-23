# Vendored sources

Foreign code copied into `e2e_devkit/vendor/`, with the commit it came from. Nothing
here is edited by hand; a fix goes upstream, or into a devkit module that wraps
it.

| path | source | commit | license | why copied |
|---|---|---|---|---|
| `e2e_devkit/vendor/nuplan/` | [nuplan-devkit](https://github.com/motional/nuplan-devkit) `nuplan/common/actor_state/tracked_objects_types.py` | `e924167` | Apache-2.0, Copyright 2021 Motional | The tracked-object vocabulary used by the scorer and the evaluators. |

Only `import` statements are rewritten (`nuplan.*` to `e2e_devkit.vendor.nuplan.*`); every
numeric expression is the source's.

**There is no generator and no automated drift check.** Re-deriving one file: clone the
source repository, check out the commit named in that file's header, copy the file and
rewrite its imports to the `vendor` package. Comparing one is the same steps followed by
`diff`. Each header names a fixed commit, so upstream cannot drift; the only thing a check
could catch is a hand edit, which does not belong here.

**No devkit-original code may be added to a file under `e2e_devkit/vendor/`.** Behaviour
the upstream lacks goes in a module outside `vendor/` that calls in. A file under `vendor/`
with no provenance header is the signal; `grep -L VENDORED` over the tree finds it.

The scoring ports outside `vendor/` (`evaluation/evaluators/proposal_score/` and
`sim/proposals/`) are maintained as devkit code. Their angle wraps, frame changes, box
corners and polyline projection call `e2e_devkit.geometry`, so they are not
byte-identical to their sources and carry no VENDORED header. Tests pin the native scorer to
a reference implementation kept in `tests/fixtures/` (`pdms_reference.py`, `pdms_oracle.py`).
[NOTICE](NOTICE) credits NAVSIM (Apache-2.0), which they are ported from.
