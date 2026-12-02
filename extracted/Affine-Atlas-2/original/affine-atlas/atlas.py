"""Contextual affine relations, exact global completion and archive transport."""
from dataclasses import dataclass


def insert(basis, row):
    while row:
        pivot = row.bit_length() - 1
        if pivot not in basis:
            basis[pivot] = row
            return True
        row ^= basis[pivot]
    return False


def free_positions(basis, size):
    return [j for j in range(size) if j not in basis]


def complete(basis, value=0):
    """Homogeneous equations. Caller sets only free-coordinate bits."""
    for pivot in sorted(basis):
        if (basis[pivot] & value).bit_count() & 1:
            value ^= 1 << pivot
    return value


def unpack(word, width, length):
    mask = (1 << width) - 1
    return tuple((word >> (i * width)) & mask for i in range(length))


def pack(symbols, width):
    return sum(int(s) << (width * i) for i, s in enumerate(symbols))


@dataclass
class Fiber:
    # Constant occupies index 0 and is fixed to 1.
    basis: dict
    size: int

    @property
    def feasible(self):
        return 0 not in self.basis

    def free(self):
        return [i for i in range(1, self.size + 1) if i not in self.basis]

    def encode(self, word):
        return sum(((word >> (i - 1)) & 1) << j for j, i in enumerate(self.free()))

    def decode(self, anchor=0):
        if not self.feasible:
            return None
        seed = 1 | sum(((anchor >> j) & 1) << i for j, i in enumerate(self.free()))
        return complete(self.basis, seed) >> 1


class Atlas:
    """One task schema (input symbols 0..15). No task semantics in this module."""
    def __init__(self, width, gated=True, boundary=True):
        self.width = width
        self.gated = gated
        self.boundary = boundary
        self.bases = {}
        self.checks = {}
        self.archive = {}
        self.last_transport = []

    def gates(self, left, right):
        edge = (left == 16, right == 16) if self.boundary else ()
        return ((edge,'all'), (edge,'left',left), (edge,'right',right)) if self.gated else ((edge,'all'),)

    @staticmethod
    def edges(x):
        return zip((16,) + x, x + (16,))

    def observe(self, x, y):
        if len(x) != len(y) or any(t < 0 or t > 15 for t in x) or any(v < 0 or v >= 1 << self.width for v in y):
            raise ValueError('invalid aligned input/output')
        for (a, b), (u, v) in zip(self.edges(x), zip((0,) + y, y + (0,))):
            known = 1 | (a << 1) | (b << 6)
            row = known | (u << 11) | (v << (11 + self.width))
            for key in self.gates(a, b):
                if insert(self.bases.setdefault(key, {}), row):
                    self.checks.pop(key, None)

    def annihilators(self, key):
        if key not in self.checks:
            span = self.bases.get(key)
            dim = 11 + 2 * self.width
            self.checks[key] = () if span is None else tuple(
                complete(span, 1 << j) for j in free_positions(span, dim))
        return self.checks[key]

    def fiber(self, x):
        out = {}
        mask = (1 << self.width) - 1
        for i, (a, b) in enumerate(self.edges(x)):
            known = 1 | (a << 1) | (b << 6)
            for key in self.gates(a, b):
                for h in self.annihilators(key):
                    row = (h & known).bit_count() & 1
                    if i:
                        row |= ((h >> 11) & mask) << (1 + self.width * (i - 1))
                    if i < len(x):
                        row |= (h >> (11 + self.width)) << (1 + self.width * i)
                    insert(out, row)
        return Fiber(out, len(x) * self.width)

    def update(self, pairs, keep=False):
        """Atomic logical batch for valid deterministic records; single-threaded."""
        pairs = list(pairs)
        # Reconstruct old labels from the pre-update codebook. No stored raw labels.
        previous = {x: self.fiber(x) for x in self.archive}
        additions = {}
        for x, y in pairs:
            if len(x) != len(y) or any(not 0 <= t < 16 for t in x) or any(not 0 <= t < 1 << self.width for t in y):
                raise ValueError('invalid aligned input/output')
            word = pack(y, self.width)
            if x in self.archive and previous[x].decode(self.archive[x]) != word:
                raise ValueError('conflicting archived label')
            if x in additions and additions[x] != word:
                raise ValueError('conflicting label within batch')
            additions[x] = word
        for x, y in pairs:
            self.observe(x, y)
        self.last_transport = []
        for x, old_fiber in previous.items():
            new_fiber = self.fiber(x)
            before, after = old_fiber.free(), new_fiber.free()
            if not set(before).issubset(after):
                raise AssertionError('archive fibers must expand')
            if len(after) > len(before):
                # Newly free coordinates are computable with the old decoder.
                word = old_fiber.decode(self.archive[x])
                self.archive[x] = new_fiber.encode(word)
            self.last_transport.append(len(after)-len(before))
        if keep:
            for x, word in additions.items():
                if x not in self.archive:
                    self.archive[x] = self.fiber(x).encode(word)

    def predict(self, x):
        f = self.fiber(x)
        word = f.decode(self.archive.get(x, 0))
        return None if word is None else unpack(word, self.width, len(x))

    def structural_counts(self):
        return {'bases':len(self.bases),'basis_rows':sum(map(len,self.bases.values())),
                'keys':len(self.archive),'anchor_bits':sum(len(self.fiber(x).free()) for x in self.archive)}
