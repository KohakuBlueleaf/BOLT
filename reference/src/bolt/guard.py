"""The number type, the device, and the content-access guard with its counters.

Everything is torch float64 on one device. The device is the CPU unless the environment variable BOLT_DEVICE names
another torch device (for example `cuda`); `set_device` changes it before a scene is built.

A primitive belongs to an `owner` (a cell key, or "scene" for the global reference tracer). Every intersection test
and every material evaluation calls `G.touch(owner, n)`: it counts n tests, and counts them as OUTSIDE accesses when
the code running is not the owner's cell code (`with enter(key)` marks a cell's code). The contract renderers must end
with G.outside == 0."""

import os

import torch

DT = torch.float64
EPS = 1e-7
INF = float("inf")


class G:
    dev = torch.device(os.environ.get("BOLT_DEVICE", "cpu"))
    cell = None  # key of the cell whose code runs now (None: global code)
    outside = 0  # content accesses (tests / material reads) made outside the owning cell's code
    inside = 0
    tests = 0  # ray-primitive tests, all (brute force: a ray against a primitive = 1; a mesh = its triangles)
    count = {}  # free counters: queries, hand-overs, table reads, ...

    @classmethod
    def touch(cls, owner, n):
        cls.tests += n
        if cls.cell is not None and cls.cell == owner:
            cls.inside += n
        else:
            cls.outside += n

    @classmethod
    def add(cls, name, n):
        cls.count[name] = cls.count.get(name, 0) + int(n)

    @classmethod
    def reset(cls):
        cls.cell, cls.outside, cls.inside, cls.tests, cls.count = None, 0, 0, 0, {}

    @classmethod
    def snapshot(cls):
        return dict(
            outside=cls.outside, inside=cls.inside, tests=cls.tests, **cls.count
        )


def set_device(name):
    """The torch device every tensor of the package is made on; call it before building a scene."""
    G.dev = torch.device(name)


class enter:
    """Marks the code inside as cell `key`'s own code."""

    def __init__(self, key):
        self.key = key

    def __enter__(self):
        self.prev = G.cell
        G.cell = self.key

    def __exit__(self, *a):
        G.cell = self.prev
