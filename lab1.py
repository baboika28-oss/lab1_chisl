from collections import Counter
from functools import lru_cache
from fractions import Fraction
from statistics import median
from time import perf_counter
from pathlib import Path
import csv
import json
import platform
K = 500

def naive_power(a, y, b):
    r = 1
    for _ in range(y):
        r = (r * a) % b
    return r

def count_naive(a, b, c):
    return sum(naive_power(a, y, b) == c for y in range(b))

def count_fastpow(a, b, c):
    return sum(pow(a, y, b) == c for y in range(b))

def count_iter(a, b, c):
    r, n = 1, 0
    for y in range(b):
        if r == c:
            n += 1
        if y != b - 1:
            r = (r * a) % b
    return n

def sparse_y(b):
    return {i * (b - 1) // (K - 1) for i in range(K)}

def count_sp_naive(a, b, c):
    return sum(naive_power(a, y, b) == c for y in sparse_y(b))

def count_sp_fastpow(a, b, c):
    return sum(pow(a, y, b) == c for y in sparse_y(b))

def count_sp_iter(a, b, c):
    ys = sparse_y(b)
    r, n = 1, 0
    for y in range(b):
        if y in ys and r == c:
            n += 1
        if y != b - 1:
            r = (r * a) % b
    return n

def neighbors(p):
    a, b, c = p
    for d, sign in ((-1, '-'), (1, '+')):
        yield 'a' + sign, ((a + d) % b, b, c)
    for d, sign in ((-1, '-'), (1, '+')):
        if b + d >= 2:
            yield 'b' + sign, (a % (b + d), b + d, c % (b + d))
    for d, sign in ((-1, '-'), (1, '+')):
        yield 'c' + sign, (a, b, (c + d) % b)

def sensitivity(p, q, n, m):
    delta = max(Fraction(abs(v-u), max(abs(u), 1)) for u, v in zip(p, q))
    return Fraction(abs(m-n), max(n, 1)) / delta if delta else None

@lru_cache(maxsize=None)
def histogram(a, b):
    r = 1
    counts = [0] * b
    for _ in range(b):
        counts[r] += 1
        r = r * a % b
    return counts

def cached_count(a, b, c):
    return histogram(a, b)[c]

def details(p, model=cached_count):
    n = model(*p)
    result = []
    for name, q in neighbors(p):
        m = model(*q)
        s = sensitivity(p, q, n, m)
        if s is not None:
            result.append((name, q, m, s))
    return n, result

def kappa(p, model=cached_count):
    return max((row[3] for row in details(p, model)[1]), default=Fraction(0))

def measure(f, p):
    t0 = perf_counter()
    n = f(*p)
    first = perf_counter() - t0
    repeats = 1 if first > .3 else min(100, max(3, int(.04 / max(first, 1e-9))))
    ts = [first]
    for _ in range(repeats - 1):
        t0 = perf_counter()
        assert f(*p) == n
        ts.append(perf_counter() - t0)
    return n, median(ts), repeats

def write_csv(path, header, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def run(out):
    out.mkdir(exist_ok=True, parents=True)
    full = [count_naive, count_fastpow, count_iter]
    sparse = [count_sp_naive, count_sp_fastpow, count_sp_iter]
    data = {'environment': {'python': platform.python_version(), 'platform': platform.platform()}}
    tests = []
    for p in [(2,7,4),(2,7,3),(3,11,1),(0,7,0),(0,7,1)]:
        ns = [f(*p) for f in full]
        assert len(set(ns)) == 1
        tests.append([*p, *ns, [y for y in range(p[1]) if pow(p[0],y,p[1]) == p[2]]])
    for b in range(2, 15):
        for a in range(b):
            for c in range(b):
                assert len({f(a,b,c) for f in full} | {cached_count(a,b,c)}) == 1
    data['tests'] = tests
    data['full'] = []
    for b in [100,300,1000,3000,10000]:
        r = [measure(f,(2,b,1)) for f in full]
        assert len({x[0] for x in r}) == 1
        data['full'].append([b,r])
        print('full', b, r, flush=True)
    data['sparse'] = []
    last = {}
    for b in [10**3,10**5,10**7,10**9,10**12,10**15]:
        r = []
        for i,f in enumerate(sparse):
            est = None
            if i != 1 and i in last:
                oldb, oldt = last[i]
                est = oldt * ((b-1)/(oldb-1))
            if est is not None and est > 60:
                r.append({'estimate':est, 'base_b':oldb})
            else:
                n,t,reps = measure(f,(2,b,1))
                r.append({'n':n,'t':t,'repeats':reps})
                last[i] = b,t
        assert len({x['n'] for x in r if 'n' in x}) == 1
        data['sparse'].append([b,r])
        print('sparse', b, r, flush=True)
    data['sparse_tests'] = []
    for p in [(2,1000,1),(0,1000,0),(1,1000,1),(3,10000,7),(2,100000,1),(5,100000,0)]:
        ns = [f(*p) for f in sparse]
        assert len(set(ns)) == 1
        data['sparse_tests'].append([*p,*ns])
    rows = []
    for b in (7,11,13,17):
        for a in (2,3,5):
            for c in range(b):
                p = (a,b,c)
                n, ds = details(p)
                d = {name:m for name,q,m,s in ds}
                rows.append([a,b,c,n,d['c+'],d['a-'],d['a+'],d['b-'],d['b+']])
    data['perturbations'] = rows
    write_csv(out/'perturbations.csv', ['a','b','c','N','c+1','a-1','a+1','b-1','b+1'], rows)
    data['chosen'] = []
    for p in [(2,7,4),(2,7,3),(3,11,1),(0,7,0),(0,7,1),(2,13,0),(5,17,1),(3,13,6),(2,11,5),(5,7,1)]:
        n, ds = details(p)
        data['chosen'].append([p,n,[[name,q,m,str(s)] for name,q,m,s in ds],str(kappa(p))])
    freq = Counter()
    stats = []
    best = Fraction(-1)
    best_points = []
    stable = None
    for b in range(2,51):
        changed = 0
        for a in range(b):
            for c in range(b):
                p = (a,b,c)
                n, ds = details(p)
                freq[n] += 1
                kap = max((x[3] for x in ds), default=Fraction(0))
                changed += kap > 0
                if kap > best:
                    best, best_points = kap,[p]
                elif kap == best:
                    best_points.append(p)
                if stable is None and b >= 3 and kap == 0:
                    stable = p
        stats.append([b,changed,b*b,changed/(b*b)])
    data['research'] = {'freq':dict(sorted(freq.items())), 'stats':stats, 'best':str(best), 'best_points':best_points, 'stable':stable}
    write_csv(out/'distribution.csv',['N','count'],sorted(freq.items()))
    write_csv(out/'changed_fraction.csv',['b','changed','total','fraction'],stats)
    data['sparse_kappa'] = []
    for b in [10**6,10**9,10**12]:
        p = (2,b,1)
        n, ds = details(p,count_sp_fastpow)
        data['sparse_kappa'].append([p,n,[[name,q,m,str(s)] for name,q,m,s in ds],str(max(x[3] for x in ds))])
    data['counterexample'] = [[a,count_sp_fastpow(a,10**12,1)] for a in [0,1,2,3,5,10**12-1]]
    (out/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    return data

if __name__ == '__main__':
    run(Path(__file__).parent/'results')
