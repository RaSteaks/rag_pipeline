"""Bounded FIFO per owner, cost-aware round robin within a priority class."""

from collections import defaultdict, deque


class Lane:
    def __init__(self):
        self.owners = deque()
        self.queues = {}
        self.credit = defaultdict(int)
        self.size = 0
        self.weight = 0

    def add(self, work):
        if work.owner not in self.queues:
            self.queues[work.owner] = deque()
            self.owners.append(work.owner)
        self.queues[work.owner].append(work)
        self.size += 1

    def remove(self, work):
        q = self.queues[work.owner]
        q.remove(work)
        self.size -= 1
        if not q:
            del self.queues[work.owner]
            self.owners.remove(work.owner)
            self.credit.pop(work.owner, None)
        if not self.size:
            self.weight = 0

    def ready(self, limit):
        # A blocked task must not hold up another task owned by the same Agent.
        return {
            owner: work
            for owner, queue in self.queues.items()
            if (work := next((w for w in queue if not w.task or w.task.running < limit), None))
        }

    def choose(self, ready):
        # Each visit earns six units. A cheap request can keep the remainder;
        # a more expensive one keeps accumulating credit across visits.
        while True:
            owner = self.owners[0]
            work = ready.get(owner)
            if work:
                if self.credit[owner] < work.cost:
                    self.credit[owner] += 6
                if self.credit[owner] >= work.cost:
                    self.credit[owner] -= work.cost
                    if self.credit[owner] < work.cost:
                        self.owners.rotate(-1)
                    return work
            self.owners.rotate(-1)


def select_lane(lanes, cfg, now):
    available = []
    for i, lane in enumerate(lanes):
        ready = lane.ready(cfg.task_concurrent)
        if ready:
            available.append((lane, ready, cfg.weights[i]))
    if not available:
        return None
    # At 75% of the wait allowance, the earliest deadline takes precedence.
    urgent = [
        w
        for _, ready, _ in available
        for w in ready.values()
        if now - w.created >= 0.75 * (w.deadline - w.created)
    ]
    if urgent:
        return min(urgent, key=lambda w: w.deadline)
    for lane, _, weight in available:
        lane.weight += weight
    lane, ready, _ = max(available, key=lambda row: row[0].weight)
    lane.weight -= sum(weight for _, _, weight in available)
    return lane.choose(ready)
