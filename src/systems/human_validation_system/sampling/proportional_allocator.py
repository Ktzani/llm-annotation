"""
Proportional Allocator - Splits the slots of a group among the classes
"""
import math
from typing import Dict

from loguru import logger


class ProportionalAllocator:
    """
    Splits the slots of a round among the classes of a group.

    Responsibilities:
    - Keep each class proportional to its size in the group in EACH round:
      the class gets the floor or the ceiling of its quota (deviation < 1 document)
    - Decide who gets the ceiling by accumulated deficit, which also keeps the
      accumulated total close to the proportion
    - Ensure a minimum of documents per available class (`min_per_class`,
      used only in the 1st round; in the increments a small class may not appear)
    - Redistribute the quota of exhausted classes among those that still have documents
    """

    def __init__(self):
        logger.debug("ProportionalAllocator inicializado")

    def allocate(
        self,
        n: int,
        sizes: Dict[int, int],
        available: Dict[int, int],
        delivered: Dict[int, int],
        min_per_class: int = 0,
    ) -> Dict[int, int]:
        """
        Args:
            n: slots of the round in the group
            sizes: original size of each class in the group (defines the proportion)
            available: documents not yet delivered per class
            delivered: documents already delivered per class in the previous rounds

        Returns:
            Slots per class in this round
        """
        alloc = {c: 0 for c in sizes}
        active = [c for c in sorted(sizes) if available.get(c, 0) > 0]
        n = min(n, sum(available.get(c, 0) for c in active))
        if n <= 0:
            return alloc

        total_size = sum(sizes[c] for c in active)
        quota = {c: n * sizes[c] / total_size for c in active}
        for c in active:
            alloc[c] = min(math.floor(quota[c]), available[c])

        floor_of = {c: min(min_per_class, available[c]) for c in active}
        if min_per_class and sum(floor_of.values()) <= n:
            for c in active:
                alloc[c] = max(alloc[c], floor_of[c])
            # The minimum may exceed n: takes slots back from those furthest above their quota
            while sum(alloc.values()) > n:
                donor = max((c for c in active if alloc[c] > floor_of[c]), key=lambda c: (alloc[c] - quota[c], -c))
                alloc[donor] -= 1

        # Accumulated deficit after this round: proportional target minus what was already delivered
        total_after = sum(delivered.get(c, 0) for c in sizes) + n
        target = {c: total_after * sizes[c] / total_size for c in active}

        def priority(c):
            return (target[c] - delivered.get(c, 0) - alloc[c], quota[c] - alloc[c], -c)

        # 1st pass respects the quota ceiling (or the minimum); 2nd only acts if classes run out
        for capped in (True, False):
            while sum(alloc.values()) < n:
                eligible = [
                    c for c in active
                    if alloc[c] < available[c] and (not capped or alloc[c] < max(math.ceil(quota[c]), floor_of[c]))
                ]
                if not eligible:
                    break
                alloc[max(eligible, key=priority)] += 1

        return alloc
