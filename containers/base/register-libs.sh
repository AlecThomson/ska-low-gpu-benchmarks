#!/usr/bin/env bash
# Register every shared-library directory under /opt with the dynamic linker,
# then run ldconfig. Each project installs into its own /opt/<name> prefix, so
# this replaces per-project rpaths and LD_LIBRARY_PATH (which Apptainer would
# also have to carry). Python extension directories are left out: Python finds
# those itself.
set -euo pipefail
find /opt \( -path /opt/venv -o -path /opt/build-venv -o -path /opt/everybeam/python \
        -o -path /opt/rust -o -path /opt/cargo \) -prune \
        -o \( -type f -o -type l \) -name 'lib*.so*' -printf '%h\n' |
    sort -u > /etc/ld.so.conf.d/sksgpu.conf
ldconfig
