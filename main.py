import os
import sys

# Mask of positions 0..39 (graph size bound for this bounty).
BIT = tuple(1 << i for i in range(40))


def cover_size(n, adj):
    """Exact minimum vertex cover size for one n-vertex graph.

    adj[u] is an integer bitmask with bit v set iff edge u-v exists.
    Uses |MVC| = n - alpha, computing alpha via reductions plus a
    branch-and-bound maximum-clique search on the complement.
    """
    full = (1 << n) - 1

    # Complement adjacency: edges absent in the original (no self bit).
    cadj = [full ^ adj[v] ^ BIT[v] for v in range(n)]
    closed = [cadj[v] | BIT[v] for v in range(n)]

    def mcq(mask):
        # Maximum clique size on the complement restricted to mask,
        # which equals the maximum independent set size on the graph.
        best = 0

        def expand(depth, P):
            nonlocal best
            # Greedy colouring (Tomita) of the complement on P.
            uncolored, order, colors = P, [], []
            color = 0
            while uncolored:
                color += 1
                avail = uncolored
                while avail:
                    b = avail & -avail
                    v = b.bit_length() - 1
                    order.append(v)
                    colors.append(color)
                    uncolored ^= b
                    avail &= ~closed[v]  # drop v and its complement-neighbours
            for i in range(len(order) - 1, -1, -1):
                if depth + colors[i] <= best:
                    return  # earlier entries no better (colours non-decreasing)
                v = order[i]
                newP = P & cadj[v]
                if newP:
                    expand(depth + 1, newP)
                elif depth + 1 > best:
                    best = depth + 1
                P ^= BIT[v]
        expand(0, mask)
        return best

    def solve_mask(mask):
        # alpha restricted to mask, with reductions then components.
        offset = 0
        while mask:
            found = False
            mm = mask
            while mm:
                b = mm & -mm
                mm ^= b
                if not (mask & b):
                    continue
                v = b.bit_length() - 1
                nb = adj[v] & mask
                d = nb.bit_count()
                if d == 0:  # isolated vertex: in some maximum independent set
                    offset += 1
                    mask ^= b
                    found = True
                elif d == 1:  # leaf: in some maximum independent set
                    offset += 1
                    mask ^= b
                    mask &= ~nb
                    found = True
            if not found:
                break
        if mask == 0:
            return offset
        comps = []
        unvis = mask
        while unvis:
            seed = unvis & -unvis
            comp = c0 = seed
            c1 = 0
            frontier = seed
            unvis ^= seed
            bip = True
            turn = 0
            while frontier:
                nb = 0
                xx = frontier
                while xx:
                    bb = xx & -xx
                    xx ^= bb
                    nb |= adj[bb.bit_length() - 1]
                nb &= mask
                same = c0 if turn == 0 else c1
                if nb & same:
                    bip = False
                nxt = nb & unvis
                if turn == 0:
                    c1 |= nxt
                else:
                    c0 |= nxt
                comp |= nxt
                unvis &= ~nxt
                frontier = nxt
                turn ^= 1
            comps.append((comp, c0, c1, bip))
        if len(comps) > 1:  # independent sets add across components
            return offset + sum(solve_mask(c) for c, _, _, _ in comps)
        comp, c0, c1, bip = comps[0]
        if bip:  # Koenig: alpha = |V| - maximum matching
            match = {}

            def dfs(u, seen):
                xx = adj[u] & c1
                while xx:
                    bb = xx & -xx
                    xx ^= bb
                    vv = bb.bit_length() - 1
                    if vv in seen:
                        continue
                    seen.add(vv)
                    cur = match.get(vv)
                    if cur is None or dfs(cur, seen):
                        match[vv] = u
                        return True
                return False

            msize = 0
            xx = c0
            while xx:
                bb = xx & -xx
                xx ^= bb
                if dfs(bb.bit_length() - 1, set()):
                    msize += 1
            return offset + comp.bit_count() - msize
        return offset + mcq(mask)  # non-bipartite residual component

    return n - solve_mask(full)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    T = nums[0]
    i = 1
    answers = []
    for _ in range(T):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= BIT[v]
            adj[v] |= BIT[u]
        answers.append(str(cover_size(n, adj)))
    return "\n".join(answers) + "\n"


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        listing = os.listdir(input_dir)
    except OSError:
        listing = []
    target = None
    for name in sorted(listing):
        if name.endswith(".in"):
            target = name
            break
    if target is not None:
        path = os.path.join(input_dir, target)
        with open(path, "rb") as fh:
            data = fh.read()
        os.makedirs(output_dir, exist_ok=True)
        out_name = target[:-3] + ".out"
        out_path = os.path.join(output_dir, out_name)
        with open(out_path, "w") as fh:
            fh.write(solve(data))
        return
    data = sys.stdin.buffer.read()
    sys.stdout.write(solve(data))


if __name__ == "__main__":
    main()
