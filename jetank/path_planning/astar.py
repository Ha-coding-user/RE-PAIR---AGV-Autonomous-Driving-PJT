import heapq
import math


def heuristic(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def reconstruct_path(parent, current):
    path = [current]

    while current in parent:
        current = parent[current]
        path.append(current)

    path.reverse()

    return path


def astar(costmap, start, goal):
    h, w = costmap.shape

    def is_free(node):
        r, c = node

        if not (0 <= r < h and 0 <= c < w):
            return False

        return costmap[r, c] == 0

    # Validate start and goal
    if not is_free(start):
        print("[A*] Start is not traversable")
        return []

    if not is_free(goal):
        print("[A*] Goal is not traversable")
        return []

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1)
    ]

    open_set = []
    parent = {}
    g_score = {start: 0.0}

    heapq.heappush(
        open_set,
        (
            heuristic(start, goal),
            0.0,
            start
        )
    )

    while open_set:
        _, current_g, current = heapq.heappop(open_set)

        if current_g > g_score[current]:
            continue

        if current == goal:
            return reconstruct_path(
                parent,
                current
            )

        r, c = current

        for dr, dc in directions:
            next_node = (
                r + dr,
                c + dc
            )

            if not is_free(next_node):
                continue

            # Prevent diagonal corner cutting
            if dr != 0 and dc != 0:
                if not is_free((r + dr, c)):
                    continue

                if not is_free((r, c + dc)):
                    continue

            move_cost = math.hypot(dr, dc)

            next_g = current_g + move_cost

            if next_g >= g_score.get(
                next_node,
                float("inf")
            ):
                continue

            parent[next_node] = current
            g_score[next_node] = next_g

            next_f = (
                next_g +
                heuristic(next_node, goal)
            )

            heapq.heappush(
                open_set,
                (
                    next_f,
                    next_g,
                    next_node
                )
            )

    return []