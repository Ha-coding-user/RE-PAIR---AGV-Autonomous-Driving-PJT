import heapq
import math


def heuristic(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def astar(costmap, start, goal):
    h, w = costmap.shape

    def is_free(node):
        r, c = node

        return (
            0 <= r < h
            and 0 <= c < w
            and costmap[r, c] == 0
        )

    if not is_free(start) or not is_free(goal):
        return []

    directions = [
        (-1, 0), (1, 0),
        (0, -1), (0, 1),
        (-1, -1), (-1, 1),
        (1, -1), (1, 1)
    ]

    queue = [(heuristic(start, goal), 0.0, start)]
    parent = {}
    g_score = {start: 0.0}

    while queue:
        _, g, current = heapq.heappop(queue)

        if g > g_score[current]:
            continue

        if current == goal:
            path = [current]

            while current in parent:
                current = parent[current]
                path.append(current)

            return path[::-1]

        r, c = current

        for dr, dc in directions:
            nxt = (r + dr, c + dc)

            if not is_free(nxt):
                continue

            # Prevent diagonal corner cutting.
            if dr != 0 and dc != 0:
                if not is_free((r + dr, c)):
                    continue

                if not is_free((r, c + dc)):
                    continue

            new_g = g + math.hypot(dr, dc)

            if new_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = new_g
                parent[nxt] = current

                f = new_g + heuristic(nxt, goal)

                heapq.heappush(
                    queue,
                    (f, new_g, nxt)
                )

    return []