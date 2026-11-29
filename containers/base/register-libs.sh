#!/usr/bin/env bash
# Register the shared-library directories of our own /opt/<name> prefixes with
# the dynamic linker, then run ldconfig. Each project installs into its own
# prefix, so this replaces per-project rpaths and LD_LIBRARY_PATH (which
# Apptainer would also have to carry).
#
# Only these prefixes: the CUDA images have other things under /opt (e.g.
# /opt/nvidia/nsight-compute ships an old libstdc++ that would shadow the
# system's and break every program). Python extension directories are left
# out too: Python finds those itself.
set -euo pipefail
prefixes=(/opt/casacore /opt/everybeam /opt/astron /opt/oskar /opt/hyperdrive)
existing=()
for p in "${prefixes[@]}"; do
    [[ -d "${p}" ]] && existing+=("${p}")
done
if (( ${#existing[@]} )); then
    find "${existing[@]}" -path /opt/everybeam/python -prune \
            -o \( -type f -o -type l \) -name 'lib*.so*' -printf '%h\n' |
        sort -u > /etc/ld.so.conf.d/sksgpu.conf
else
    : > /etc/ld.so.conf.d/sksgpu.conf
fi
cat /etc/ld.so.conf.d/sksgpu.conf
ldconfig
