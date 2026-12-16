"""32 Road Networks: multi-source Dijkstra, tuned for CPU time.

Per map, one of three engines (chosen from N, M and a weight sample):
- dense small maps: min-weight matrix + O(N^2) Dijkstra, which collapses
  parallel roads while building the matrix and never touches a heap;
- small integer weights: Dial's circular-bucket Dijkstra, aborted to
  the heap if it scans more than N empty buckets (long thin chains
  would otherwise pay O(max distance) for empty buckets);
- otherwise: binary heap (_heapq, the C module, so no heapq.py compile)
  holding packed ints (dist << 13) | node, adjacency as (w, v) tuples.
Distances accumulate into the answer as nodes settle, so no final scan
of the distance array is needed.
"""
import gc
import os
try:
    from _heapq import heappop, heappush
except ImportError:  # pragma: no cover - _heapq ships with CPython
    from heapq import heappop, heappush

gc.disable()

INF = 1 << 62


def solve(data):
    nums = list(map(int, data.split()))
    p = 1
    out = []
    push = heappush
    pop = heappop
    for _ in range(nums[0]):
        n, m, s = nums[p], nums[p + 1], nums[p + 2]
        p += 3
        # Dedupe hubs (S <= 10, ~2 us) so the shortcuts below stay
        # correct even if a hub were listed twice.
        hubs = list(dict.fromkeys(nums[p:p + s]))
        p += s
        s = len(hubs)
        end = p + 3 * m
        if s == n:  # every node is a hub
            out.append(f"{n} 0")
            p = end
            continue
        if m == 0:
            out.append(f"{s} 0")
            p = end
            continue

        if n <= 120 and m >= 200 * n:
            # Dense: keep only the shortest parallel road per ordered pair.
            mat = [[INF] * n for _ in range(n)]
            for u, v, w in zip(nums[p:end:3], nums[p + 1:end:3],
                               nums[p + 2:end:3]):
                row = mat[u]
                if w < row[v]:
                    row[v] = w
            p = end
            dist = [INF] * n
            for h in hubs:
                dist[h] = 0
            seen = bytearray(n)
            cnt = 0
            total = 0
            for _ in range(n):
                best = min(dist)
                if best >= INF:
                    break
                u = dist.index(best)
                seen[u] = 1
                cnt += 1
                total += best
                cand = list(map(best.__add__, mat[u]))
                dist = [INF if done else (x if x < y else y)
                        for done, x, y in zip(seen, dist, cand)]
            out.append(f"{cnt} {total}")
            continue

        # Small weights? Sample first; only pay for a full max() scan when
        # the sample suggests Dial's buckets could apply.
        ws = None
        cmax = -1
        if m >= 2 * n and max(nums[p + 2:p + 2 + 3 * min(m, 48):3]) <= 128:
            ws = nums[p + 2:end:3]
            cmax = max(ws)

        adj = [[] for _ in range(n)]
        if ws is None:
            ws = nums[p + 2:end:3]
        for u, v, w in zip(nums[p:end:3], nums[p + 1:end:3], ws):
            adj[u].append((w, v))
        p = end

        dist = [INF] * n
        seen = bytearray(n)
        cnt = 0
        total = 0
        heap = []
        if 0 <= cmax <= 128:
            # Dial: queued distances always lie in [d, d + cmax], so a
            # circular array of cmax + 1 buckets suffices. A node's first
            # pop is at its final distance, hence the seen-only check.
            # Empty-bucket scans are counted (only in the empty branch,
            # never on the hot path): past N of them the map is a long
            # thin chain where scanning costs O(max distance), so the
            # queued buckets are poured into the heap and Dijkstra
            # continues there with dist/seen/cnt/total carried over.
            # Beneficial Dial maps scan far fewer (zero/grid/random
            # measured <= 0.41*N empty), so they never abort.
            size = cmax + 1
            buckets = [[] for _ in range(size)]
            for h in hubs:
                dist[h] = 0
                buckets[0].append(h)
            d = 0
            bi = 0
            inq = len(hubs)
            empty = 0
            while inq:
                bucket = buckets[bi]
                if not bucket:
                    empty += 1
                    if empty > n:
                        for idx, queued in enumerate(buckets):
                            if queued:
                                off = idx - bi
                                if off < 0:
                                    off += size
                                base = (d + off) << 13
                                for v in queued:
                                    push(heap, base | v)
                        break
                    d += 1
                    bi += 1
                    if bi == size:
                        bi = 0
                    continue
                u = bucket.pop()
                inq -= 1
                if seen[u]:
                    continue
                seen[u] = 1
                cnt += 1
                total += d
                for w, v in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        idx = bi + w
                        if idx >= size:
                            idx -= size
                        buckets[idx].append(v)
                        inq += 1
            else:
                heap = None  # Dial finished; no heap phase
        else:
            for h in hubs:
                dist[h] = 0
                push(heap, h)  # packed (0 << 13) | h
        if heap is not None:
            while heap:
                item = pop(heap)
                u = item & 8191
                if seen[u]:
                    continue
                seen[u] = 1
                d = item >> 13
                cnt += 1
                total += d
                for w, v in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append(f"{cnt} {total}")
    return "\n".join(out) + "\n"


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    stem = name[:-3] if name.endswith(".in") else name.rsplit(".", 1)[0]
    path = "/output/" + stem + ".out"
    with open(path, "w") as f:
        f.write(solve(data))
    os.chmod(path, 0o644)  # world-readable regardless of umask


if __name__ == "__main__":
    main()
