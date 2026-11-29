#!/usr/bin/env python3
"""Write /opt/sksgpu-build.json, the build record every benchmark row includes.

    build-record <image> [SOURCE_ARG ...]

Reads the cluster settings (CLUSTER, GPU, MARCH, CUDA_ARCH, REVISION) and the
named source refs from the environment (the stage's Dockerfile ARGs), and adds
the core stages' refs (casacore, EveryBeam) from /opt/sksgpu-core.json.
"""

import json
import os
import sys
from pathlib import Path


def main() -> None:
    image, *sources = sys.argv[1:]
    env = os.environ
    march = env.get("MARCH", "")
    core = Path("/opt/sksgpu-core.json")
    refs = json.loads(core.read_text())["refs"] if core.exists() else {}
    refs.update({name.lower(): env.get(name, "") for name in sources})
    record = {
        "image": image,
        "cluster": env.get("CLUSTER", ""),
        "gpu": env.get("GPU", ""),
        "march": march,
        "cuda_arch": env.get("CUDA_ARCH", ""),
        "cflags": f"-O3 -march={march}",
        "revision": env.get("REVISION", ""),
        "refs": refs,
    }
    Path("/opt/sksgpu-build.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
