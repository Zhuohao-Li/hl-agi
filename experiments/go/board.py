"""Replay a recorded game using row-major point numbers on an empty board."""

SIZE = 19
PASS = SIZE * SIZE
KOMI = 7.5


def adjacent(point):
    row, col = divmod(point, SIZE)
    if row > 0:
        yield point - SIZE
    if row < SIZE - 1:
        yield point + SIZE
    if col > 0:
        yield point - 1
    if col < SIZE - 1:
        yield point + 1


NEIGHBORS = [tuple(adjacent(p)) for p in range(PASS)]


def surrounded(board, start):
    """Return the connected stones only if the group has no liberties."""
    color = board[start]
    group, stack = {start}, [start]
    while stack:
        for p in NEIGHBORS[stack.pop()]:
            if board[p] == ".":
                return set()
            if board[p] == color and p not in group:
                group.add(p)
                stack.append(p)
    return group


def replay(moves):
    board = ["."] * PASS
    seen = {"".join(board)}
    captures = {"B": 0, "W": 0}
    passes = 0
    color, other = "B", "W"
    for ply, point in enumerate(moves, 1):
        if passes == 2:
            raise ValueError(f"Move {ply} after two passes")
        if point == PASS:
            passes += 1
        else:
            passes = 0
            if not 0 <= point < PASS or board[point] != ".":
                raise ValueError(f"Invalid point {point} on move {ply}")
            board[point] = color
            for neighbor in NEIGHBORS[point]:
                if board[neighbor] == other:
                    for taken in surrounded(board, neighbor):
                        board[taken] = "."
                        captures[color] += 1
            if surrounded(board, point):
                raise ValueError(f"Suicide on move {ply}")
            position = "".join(board)
            if position in seen:
                raise ValueError(f"Positional superko on move {ply}")
            seen.add(position)
        color, other = other, color
    return board, captures


def area_margin(board):
    """Black minus white with komi. Empty regions touching both sides cancel."""

    def reach(color):
        points = {p for p, value in enumerate(board) if value == color}
        stack = list(points)
        while stack:
            for p in NEIGHBORS[stack.pop()]:
                if board[p] == "." and p not in points:
                    stack.append(p)
                    points.add(p)
        return len(points)

    return reach("B") - reach("W") - KOMI


def render(board):
    lines = ["   " + " ".join(f"{x:2}" for x in range(SIZE))]
    for row in range(SIZE):
        cells = board[row * SIZE : (row + 1) * SIZE]
        lines.append(f"{row:2} " + " ".join(f"{cell:>2}" for cell in cells))
    return "\n".join(lines)
