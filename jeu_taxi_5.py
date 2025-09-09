# Version améliorée avec nouvelles fonctionnalités
from heapq import heappush, heappop
import gymnasium as gym
from collections import deque
import time
import random
import statistics

# ---------- Configuration et utilitaires ----------
NROWS, NCOLS = 5, 5


def cell(r, c):
    return r * NCOLS + c


def rc(idx):
    return divmod(idx, NCOLS)


LOC = {
    "R": cell(0, 0), "G": cell(0, 4),
    "Y": cell(4, 0), "B": cell(4, 3),
}


# ---------- Construction adjacences ----------
def build_adj_from_gym():
    with gym.make("Taxi-v3") as env:
        adj = {cell(r, c): [] for r in range(NROWS) for c in range(NCOLS)}
        MOVE_ACTIONS = [0, 1, 2, 3]
        for r in range(NROWS):
            for c in range(NCOLS):
                s = env.unwrapped.encode(r, c, 0, 0)
                allowed_next = set()
                for a in MOVE_ACTIONS:
                    for prob, ns, _rew, _done in env.unwrapped.P[s][a]:
                        tr, tc, _pl, _dest = env.unwrapped.decode(ns)
                        if (tr, tc) != (r, c):
                            allowed_next.add(cell(tr, tc))
                adj[cell(r, c)] = sorted(allowed_next)
        return adj


# ---------- Variables globales ----------
ADJ = None
DIST = None


# ---------- Modèle STRIPS ----------
def dir_name(u, v):
    (ur, uc), (vr, vc) = rc(u), rc(v)
    if vr == ur + 1 and vc == uc: return "S"
    if vr == ur - 1 and vc == uc: return "N"
    if vr == ur and vc == uc + 1: return "E"
    if vr == ur and vc == uc - 1: return "W"
    return "Move"


def successors(state):
    global ADJ
    if ADJ is None:
        ADJ = build_adj_from_gym()

    taxi, pass_loc, dest, in_taxi = state
    succ = []

    for v in ADJ[taxi]:
        new_pass = pass_loc if not in_taxi else -1
        succ.append((dir_name(taxi, v), (v, new_pass, dest, in_taxi)))

    if (not in_taxi) and (taxi == pass_loc):
        succ.append(("Pickup", (taxi, -1, dest, True)))

    if in_taxi and (taxi == dest):
        succ.append(("Dropoff", (taxi, dest, dest, False)))

    return succ


def is_goal(state):
    taxi, pass_loc, dest, in_taxi = state
    return (not in_taxi) and (pass_loc == dest)


# ---------- Heuristiques multiples ----------
def manhattan(a, b):
    ar, ac = rc(a)
    br, bc = rc(b)
    return abs(ar - br) + abs(ac - bc)


def precompute_dist():
    global ADJ
    if ADJ is None:
        ADJ = build_adj_from_gym()

    V = NROWS * NCOLS
    INF = 10 ** 9
    dist = [[INF] * V for _ in range(V)]

    for s in range(V):
        dist[s][s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in ADJ[u]:
                if dist[s][v] == INF:
                    dist[s][v] = dist[s][u] + 1
                    dq.append(v)
    return dist


def h_manhattan(state):
    taxi, pass_loc, dest, in_taxi = state
    if in_taxi:
        return manhattan(taxi, dest) + 1
    else:
        return manhattan(taxi, pass_loc) + 1 + manhattan(pass_loc, dest) + 1


def h_dist(state):
    global DIST
    if DIST is None:
        DIST = precompute_dist()
    taxi, pass_loc, dest, in_taxi = state
    if in_taxi:
        return DIST[taxi][dest] + 1
    else:
        return DIST[taxi][pass_loc] + 1 + DIST[pass_loc][dest] + 1


# NOUVELLE heuristique : composite pondérée
def h_composite(state, w_dist=0.8, w_manhattan=0.2):
    """Combine distance réelle et Manhattan avec pondération"""
    return w_dist * h_dist(state) + w_manhattan * h_manhattan(state)


# NOUVELLE heuristique : avec pénalité de détour
def h_penalty(state):
    """Ajoute une pénalité si le taxi doit faire un détour"""
    global DIST
    if DIST is None:
        DIST = precompute_dist()

    taxi, pass_loc, dest, in_taxi = state
    base_h = h_dist(state)

    # Pénalité si on s'éloigne de la ligne directe optimale
    if not in_taxi:
        direct_dist = DIST[pass_loc][dest]
        current_path = DIST[taxi][pass_loc] + DIST[pass_loc][dest]
        penalty = max(0, current_path - direct_dist) * 0.1
        return base_h + penalty
    return base_h


# ---------- Algorithmes de recherche ----------
def astar(start, heuristic, max_expanded=10000):
    pq = []
    heappush(pq, (heuristic(start), 0, start, None, None))
    best_g, parents = {}, {}
    expanded = 0
    pushed = 1
    start_time = time.time()

    while pq and expanded < max_expanded:
        f, g, s, parent, act = heappop(pq)
        if s in best_g and best_g[s] <= g:
            continue
        best_g[s] = g
        parents[s] = (parent, act)
        expanded += 1

        if is_goal(s):
            actions = []
            cur = s
            while parents[cur][0] is not None:
                actions.append(parents[cur][1])
                cur = parents[cur][0]
            actions.reverse()
            return actions, {
                "expanded": expanded,
                "pushed": pushed,
                "time": time.time() - start_time,
                "success": True
            }

        for a, s2 in successors(s):
            g2 = g + 1
            heappush(pq, (g2 + heuristic(s2), g2, s2, s, a))
            pushed += 1

    return None, {
        "expanded": expanded,
        "pushed": pushed,
        "time": time.time() - start_time,
        "success": False
    }


def greedy_best_first(start, heuristic, max_expanded=10000):
    pq = []
    heappush(pq, (heuristic(start), 0, start, None, None))
    seen = set()
    parents = {}
    expanded = 0
    start_time = time.time()

    while pq and expanded < max_expanded:
        f, g, s, parent, act = heappop(pq)
        if s in seen:
            continue
        seen.add(s)
        parents[s] = (parent, act)
        expanded += 1

        if is_goal(s):
            actions = []
            cur = s
            while parents[cur][0] is not None:
                actions.append(parents[cur][1])
                cur = parents[cur][0]
            actions.reverse()
            return actions, {
                "expanded": expanded,
                "time": time.time() - start_time,
                "success": True
            }

        for a, s2 in successors(s):
            heappush(pq, (heuristic(s2), g + 1, s2, s, a))

    return None, {
        "expanded": expanded,
        "time": time.time() - start_time,
        "success": False
    }


# NOUVEL algorithme : IDA* (Iterative Deepening A*)
def ida_star(start, heuristic):
    def dfs(state, g, threshold, path, visited):
        nonlocal expanded
        f = g + heuristic(state)
        if f > threshold:
            return f, None
        if is_goal(state):
            return f, path

        expanded += 1
        visited.add(state)
        min_t = float('inf')

        for action, next_state in successors(state):
            if next_state not in visited:
                t, result = dfs(next_state, g + 1, threshold, path + [action], visited)
                if result is not None:
                    return t, result
                min_t = min(min_t, t)

        visited.remove(state)
        return min_t, None

    threshold = heuristic(start)
    expanded = 0
    start_time = time.time()

    while True:
        visited = set()
        t, result = dfs(start, 0, threshold, [], visited)
        if result is not None:
            return result, {
                "expanded": expanded,
                "time": time.time() - start_time,
                "success": True
            }
        if t == float('inf'):
            break
        threshold = t

    return None, {
        "expanded": expanded,
        "time": time.time() - start_time,
        "success": False
    }


def dijkstra(start, max_expanded=10000):
    pq = []
    counter = 0
    heappush(pq, (0, counter, start, None, None))
    best_g = {}
    parents = {}
    expanded = 0
    start_time = time.time()

    while pq and expanded < max_expanded:
        g, _, s, parent, act = heappop(pq)

        if s in best_g and best_g[s] <= g:
            continue

        best_g[s] = g
        parents[s] = (parent, act)
        expanded += 1

        if is_goal(s):
            actions = []
            cur = s
            while parents[cur][0] is not None:
                actions.append(parents[cur][1])
                cur = parents[cur][0]
            actions.reverse()
            return actions, {
                "expanded": expanded,
                "time": time.time() - start_time,
                "success": True
            }

        for a, s2 in successors(s):
            g2 = g + 1
            counter += 1
            heappush(pq, (g2, counter, s2, s, a))

    return None, {
        "expanded": expanded,
        "time": time.time() - start_time,
        "success": False
    }


# ---------- Génération d'instances ----------
def start_from_gym(seed=None):
    with gym.make("Taxi-v3") as env:
        obs, info = env.reset(seed=seed)
        tr, tc, pass_idx, dest_idx = env.unwrapped.decode(obs)
        names = ["R", "G", "Y", "B"]
        pass_name = names[pass_idx]
        dest_name = names[dest_idx]
        start = (tr * 5 + tc, LOC[pass_name], LOC[dest_name], False)
        return start, pass_name, dest_name


def generate_random_instance():
    """Génère une instance aléatoire"""
    taxi_pos = random.randint(0, 24)
    locs = list(LOC.values())
    pass_loc = random.choice(locs)
    dest_loc = random.choice([l for l in locs if l != pass_loc])
    return (taxi_pos, pass_loc, dest_loc, False)


# ---------- Benchmark et analyse ----------
def benchmark_algorithms(num_instances=10, random_seed=42):
    """Compare tous les algorithmes sur plusieurs instances"""
    random.seed(random_seed)

    algorithms = [
        ("Greedy (Manhattan)", lambda s: greedy_best_first(s, h_manhattan)),
        ("Greedy (DIST)", lambda s: greedy_best_first(s, h_dist)),
        ("Greedy (Composite)", lambda s: greedy_best_first(s, h_composite)),
        ("A* (Manhattan)", lambda s: astar(s, h_manhattan)),
        ("A* (DIST)", lambda s: astar(s, h_dist)),
        ("A* (Penalty)", lambda s: astar(s, h_penalty)),
        ("IDA* (DIST)", lambda s: ida_star(s, h_dist)),
        ("Dijkstra", lambda s: dijkstra(s))
    ]

    results = {name: {"lengths": [], "expanded": [], "times": []}
               for name, _ in algorithms}

    print(f"=== BENCHMARK SUR {num_instances} INSTANCES ===\n")

    for i in range(num_instances):
        if i < 5:  # Premières instances depuis Gym
            instance, pass_name, dest_name = start_from_gym(seed=i)
            print(f"Instance {i + 1} (Gym seed={i}): {pass_name} -> {dest_name}")
        else:  # Instances aléatoires
            instance = generate_random_instance()
            print(f"Instance {i + 1} (Random): {instance}")

        for name, algo_func in algorithms:
            plan, stats = algo_func(instance)
            if stats["success"] and plan:
                results[name]["lengths"].append(len(plan))
                results[name]["expanded"].append(stats["expanded"])
                results[name]["times"].append(stats["time"])
            else:
                print(f"  {name}: ÉCHEC")

    # Statistiques finales
    print("\n=== STATISTIQUES GLOBALES ===")
    print(f"{'Algorithme':<20} {'Longueur moy.':<12} {'Expanded moy.':<12} {'Temps moy. (ms)':<15} {'Succès':<7}")
    print("-" * 75)

    for name in results:
        r = results[name]
        if r["lengths"]:
            avg_len = statistics.mean(r["lengths"])
            avg_exp = statistics.mean(r["expanded"])
            avg_time = statistics.mean(r["times"]) * 1000  # en ms
            success_rate = len(r["lengths"]) / num_instances * 100
            print(f"{name:<20} {avg_len:<12.1f} {avg_exp:<12.1f} {avg_time:<15.2f} {success_rate:<7.0f}%")
        else:
            print(f"{name:<20} {'N/A':<12} {'N/A':<12} {'N/A':<15} {'0':<7}%")


def analyze_heuristic_quality():
    """Analyse la qualité des heuristiques"""
    print("\n=== ANALYSE DES HEURISTIQUES ===")

    # Test sur quelques états
    test_states = [
        (0, LOC["R"], LOC["B"], False),  # Taxi en (0,0), pass R->B
        (12, LOC["G"], LOC["Y"], True),  # Taxi au milieu, passager à bord G->Y
        (20, LOC["Y"], LOC["R"], False),  # Taxi en (4,0), pass Y->R
    ]

    heuristics = [
        ("Manhattan", h_manhattan),
        ("DIST", h_dist),
        ("Composite", h_composite),
        ("Penalty", h_penalty)
    ]

    for i, state in enumerate(test_states):
        print(f"\nÉtat test {i + 1}: {state}")
        # Calcul du coût optimal réel avec Dijkstra
        optimal_plan, _ = dijkstra(state)
        optimal_cost = len(optimal_plan) if optimal_plan else "∞"

        print(f"Coût optimal réel: {optimal_cost}")
        for name, h_func in heuristics:
            h_val = h_func(state)
            print(f"  {name:<12}: h={h_val:<3.1f}")


def main():
    print("=== TEST RAPIDE ===")
    start, pass_name, dest_name = start_from_gym(seed=26)
    print(f"Instance: {pass_name} -> {dest_name}, Start: {start}\n")

    # Exécute explicitement chaque algo que tu veux comparer
    plan_gM, st_gM = greedy_best_first(start, h_manhattan)
    plan_gD, st_gD = greedy_best_first(start, h_dist)
    plan_a,  st_a  = astar(start, h_dist)
    plan_d,  st_d  = dijkstra(start)

    def plen(p): return len(p) if p else None

    print("Greedy (Manhattan) -> len={:<3} | expanded={:<5} | time={:.1f}ms"
          .format(plen(plan_gM), st_gM["expanded"], st_gM["time"]*1000))
    print("Greedy (DIST)      -> len={:<3} | expanded={:<5} | time={:.1f}ms"
          .format(plen(plan_gD), st_gD["expanded"], st_gD["time"]*1000))
    print("A*     (DIST)      -> len={:<3} | expanded={:<5} | time={:.1f}ms"
          .format(plen(plan_a),  st_a["expanded"],  st_a["time"]*1000))
    print("Dijkstra (UCS)     -> len={:<3} | expanded={:<5} | time={:.1f}ms"
          .format(plen(plan_d),  st_d["expanded"],  st_d["time"]*1000))

    # Imprime les plans avec la bonne étiquette
    if plan_a:
        print("\nPlan (A* DIST):")
        print(" -> ".join(plan_a))
    if plan_d:
        print("\nPlan (Dijkstra):")
        print(" -> ".join(plan_d))
    if plan_gD and plan_gD != plan_a:
        print("\nPlan (Greedy DIST):")
        print(" -> ".join(plan_gD))
    if plan_gM and plan_gM not in (plan_gD, plan_a):
        print("\nPlan (Greedy Manhattan):")
        print(" -> ".join(plan_gM))

    # Bench & analyse (optionnels; laissent beaucoup de logs)
    benchmark_algorithms(num_instances=20)
    analyze_heuristic_quality()



if __name__ == "__main__":
    main()