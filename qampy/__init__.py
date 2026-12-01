try:
    # written by setuptools-scm at build/install time from the git tag
    from ._version import __version__
except ImportError:  # running from a source tree that was never built
    __version__ = "unknown"
