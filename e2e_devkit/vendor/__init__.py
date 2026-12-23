"""Third-party code, copied rather than depended on.

Everything under here is foreign and must not be edited by hand: fixes belong
upstream, or in a devkit module that wraps this one.  ``VENDOR.md`` names the
source and commit of every file, and the header on each file repeats it.

The rule this package exists to enforce is that no devkit-original code lives
inside a vendored file.  The old tree broke it -- a file whose header promised
"every numeric expression is byte-identical to the source" contained a function
that had no upstream at all -- and once that is true of one file, the header
means nothing on any of them.
"""
