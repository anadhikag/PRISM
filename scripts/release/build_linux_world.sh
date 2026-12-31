#!/bin/sh
# Run in a disposable CPython 3.11 build environment with g++.
set -eu
python -m pip install --only-binary=:all: --index-url https://pypi.org/simple \
  numpy==2.4.6 setuptools==80.9.0 wheel==0.45.1 Cython==3.1.2
python -m pip wheel --no-deps --no-build-isolation -w "$1" \
  'https://files.pythonhosted.org/packages/a5/0f/c78d631ffbb4c1aaebf80ff2bf9e791213b381dbe404f9ce1a3eb3672931/pyworld-0.3.5.tar.gz#sha256=1b93e53cddb67a0e4faa34d6cf919ac6c662feb1c8c0ed901d71b595ab396aa3'
