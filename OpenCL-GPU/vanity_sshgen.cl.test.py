#!/usr/bin/env python3
"""Known-answer test for the vanity_search kernel (vanity_sshgen.cl).

Runs the production kernel on random seeds and checks that every public key
it computes is the one the cryptography library derives from the same seed.

Usage:
    python3 vanity_sshgen.cl.test.py [device_index] [workgroups]

device_index: index in the list printed by the test (default: first GPU,
              or the first OpenCL device if there is no GPU)
workgroups:   number of 32-item workgroups to run (default: 64)
"""

import os
import sys
import ctypes

import pyopencl as cl
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives import serialization

from ssh_ed25519_vanity_gpu_opencl import inline_cl

LOCAL_SIZE = 32


def main():
    devices = [d for p in cl.get_platforms() for d in p.get_devices()]
    if not devices:
        print("No OpenCL devices found")
        return 1
    for i, d in enumerate(devices):
        print(f"  [{i}] {d.platform.name}: {d.name} "
              f"({cl.device_type.to_string(d.type)})")
    if len(sys.argv) > 1:
        dev = devices[int(sys.argv[1])]
    else:
        gpus = [d for d in devices if d.type & cl.device_type.GPU]
        dev = (gpus or devices)[0]
    groups = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    n = LOCAL_SIZE * groups
    print(f"Device: {dev.name}, {n} seeds")

    here = os.path.dirname(os.path.abspath(__file__))
    ctx = cl.Context([dev])
    queue = cl.CommandQueue(ctx)
    src = inline_cl(os.path.join(here, 'vanity_sshgen.cl'), here)
    kernel = cl.Kernel(cl.Program(ctx, src).build(), 'vanity_search')

    mf = cl.mem_flags
    seeds = os.urandom(32 * n)
    seeds_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=seeds)
    results_buf = cl.Buffer(ctx, mf.READ_WRITE, 4 * n)
    pubkey_buf = cl.Buffer(ctx, mf.READ_WRITE, 32 * n)
    found_buf = cl.Buffer(ctx, mf.READ_WRITE, 68 * n)
    count_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR,
                          hostbuf=bytes(4))
    # No patterns: only the public keys are checked.
    pat_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=bytes(32))

    kernel.set_args(seeds_buf, ctypes.c_int32(n),
                    pat_buf, pat_buf, pat_buf, ctypes.c_int32(0),
                    results_buf, pubkey_buf, found_buf, count_buf)
    cl.enqueue_nd_range_kernel(queue, kernel, (n,), (LOCAL_SIZE,))
    pubkeys = bytearray(32 * n)
    cl.enqueue_copy(queue, pubkeys, pubkey_buf).wait()

    bad = []
    for i in range(n):
        seed = seeds[32 * i:32 * (i + 1)]
        expected = ed25519.Ed25519PrivateKey.from_private_bytes(seed) \
            .public_key().public_bytes(encoding=serialization.Encoding.Raw,
                                       format=serialization.PublicFormat.Raw)
        if bytes(pubkeys[32 * i:32 * (i + 1)]) != expected:
            bad.append(i)

    print(f"{n - len(bad)}/{n} public keys match the cryptography library")
    if bad:
        lanes = sorted(set(i % LOCAL_SIZE for i in bad))
        print(f"FAIL: wrong keys in workgroup lanes {lanes}")
        return 1
    print("PASS")
    return 0


if __name__ == '__main__':
    sys.exit(main())
