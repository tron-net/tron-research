"""Mutable execution state. Counters, weights and external traces are not retained facts."""
from time import perf_counter_ns
import pickle
import sys

NONE = 255
EXACT = [list(range(8)), list(range(1, 8)) + [0]]


class Graph:
    def __init__(self, ops, table=EXACT):
        self.table = table
        self.reset(ops)

    def reset(self, ops):
        self.op, self.literal, self.dest = [bytearray([NONE])*64 for _ in range(3)]
        for i, bit in ops.items():
            self.op[i] = bit
        self.reads = self.writes = self.changed = self.add = self.remove = 0

    def dump(self):
        return bytes(self.op + self.literal + self.dest)

    def load(self, data):
        if len(data) != 192:
            raise ValueError("invalid state")
        self.op, self.literal, self.dest = (bytearray(data[i:i+64]) for i in (0, 64, 128))

    def storage(self):
        return 192

    def allocated(self):
        return sum(sys.getsizeof(v) for v in vars(self).values() if isinstance(v, bytearray))

    def row(self, i):
        return self.op[i], self.literal[i], self.dest[i]

    def store(self, i, value, target):
        self.literal[i], self.dest[i] = value, target

    def apply(self, bit, value):
        return value if bit == NONE or value == NONE else self.table[bit][value]

    def query(self, i, path):
        bits = []
        while True:
            self.reads += 1
            path.append(i)
            bit, value, target = self.row(i)
            if bit != NONE:
                bits.append(bit)
            if target == NONE:
                break
            i = target
        for bit in reversed(bits):
            value = self.apply(bit, value)
        return value

    def update(self, e, action):
        i = e.node
        value, target = e.value, NONE
        if e.a >= 0:
            parent = (e.a, e.b)[action % 2]
            if action < 2:
                value, target = NONE, parent
            else:
                value = self.query(parent, [])
        self.reads += 1
        _, old, edge = self.row(i)
        self.writes += 1
        self.changed += (old, edge) != (value, target)
        self.add += edge != target and target != NONE
        self.remove += edge != target and edge != NONE
        self.store(i, value, target)


class Pointer(Graph):
    def reset(self, ops):
        super().reset({})
        del self.op, self.literal, self.dest
        self.nodes = {i: (b, NONE, NONE) for i, b in ops.items()}

    def row(self, i):
        return self.nodes.get(i, (NONE, NONE, NONE))

    def store(self, i, value, target):
        self.nodes[i] = self.row(i)[0], value, target

    def query(self, i, path):
        self.reads += 1
        path.append(i)
        bit, value, target = self.nodes[i]
        if target != NONE:
            value = self.query(target, path)
        return self.apply(bit, value)

    def storage(self):
        return sys.getsizeof(self.nodes) + sum(map(sys.getsizeof, self.nodes.values()))

    allocated = storage

    def dump(self):
        return pickle.dumps(self.nodes)

    def load(self, data):
        self.nodes = pickle.loads(data)


class Eager(Graph):
    """Explicit reverse incidence matrix and materialized answers."""
    def reset(self, ops):
        super().reset(ops)
        self.index = bytearray(64*64)
        self.cache = bytearray([NONE])*64

    def dump(self):
        return super().dump() + self.index + self.cache

    def load(self, data):
        super().load(data[:192])
        self.index, self.cache = bytearray(data[192:-64]), bytearray(data[-64:])

    def storage(self):
        return 192 + len(self.index) + len(self.cache)

    def store(self, i, value, target):
        old = self.dest[i]
        if old != target:
            for t, flag in ((old, 0), (target, 1)):
                if t != NONE:
                    self.index[t*64+i] = flag
                    self.writes += 1
                    self.changed += 1
        super().store(i, value, target)
        self.refresh(i)

    def refresh(self, i):
        bit, value, target = self.row(i)
        self.reads += 1
        if target != NONE:
            value = self.query(target, [])
        result = self.apply(bit, value)
        self.reads += 1
        self.changed += self.cache[i] != result
        self.cache[i] = result
        self.writes += 1
        self.reads += 64
        for j, flag in enumerate(self.index[i*64:i*64+64]):
            if flag:
                self.refresh(j)

    def query(self, i, path):
        path.append(i)
        self.reads += 1
        return self.cache[i]


def replay(ep, decisions, table, mode, timings):
    state = {"pointer": Pointer, "eager": Eager}.get(mode, Graph)(ep.ops, table)
    answers, paths, costs = [], [], {}
    updates, queries = timings
    for p, phase in enumerate(ep.phases):
        writes, changed = state.writes, state.changed
        if p == 1 and mode == "restore":
            previous = state.dest[:]
        for e in phase:
            action = decisions.get(e)
            if action is not None:
                if mode == "snapshot":
                    action = 2 + action % 2
                if mode == "live":
                    action %= 2
            start = perf_counter_ns()
            state.update(e, action)
            updates.append(perf_counter_ns()-start)
        if p == 1:
            costs.update(redirect=state.writes-writes, diff=state.changed-changed)
            if mode == "restore":
                # Only replace adjacency. A missing input returns NONE.
                state.dest[:] = previous
        if p == 2:
            data = state.dump()
            state.reset({})
            state.load(data)
            if state.dump() != data:
                raise AssertionError("reload mismatch")
        values, trace = [], []
        for node in ep.leaves:
            path = []
            start = perf_counter_ns()
            answer = state.query(node, path)
            queries.append(perf_counter_ns()-start)
            values.append(answer)
            trace.append(path)
        answers.append(values)
        paths.append(trace)
    costs.update(bytes=state.storage(), allocated=state.allocated(), **{k: getattr(state, k) for k in
                                         ("writes", "changed", "add", "remove", "reads")})
    return answers, paths, costs
