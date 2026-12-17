"""Request-level routing by word TF-IDF and spherical k-means."""
from collections import Counter
import math
import random
import re


def _words(text):
    if not isinstance(text, str):
        raise ValueError("expected string prompts")
    return re.findall(r"\w+", text.casefold())


def _normalize(vector):
    norm = math.sqrt(math.fsum(v*v for v in vector.values()))
    return {w: v/norm for w, v in vector.items()}


def _similarity(point, center):
    return math.fsum(v*center.get(w, 0) for w, v in point.items())


class PromptRouter:
    def __init__(self, idf, centers):
        self.idf = idf
        self.centers = centers

    def _vector(self, prompt):
        return _normalize({w: n*self.idf[w] for w, n in Counter(_words(prompt)).items() if w in self.idf})

    def _route(self, point):
        return max(range(len(self.centers)), key=lambda i: _similarity(point, self.centers[i]))

    @classmethod
    def fit(cls, prompts, k, *, seed=1234):
        if not isinstance(prompts, (list, tuple)) or type(k) is not int or not 1 <= k <= len(prompts):
            raise ValueError("expected training prompts and a feasible positive k")
        docs = sorted(prompts, key=str)
        df = Counter(w for p in docs for w in set(_words(p)))
        router = cls({w: math.log((1+len(docs))/(1+n))+1 for w, n in df.items()}, [])
        points = [router._vector(p) for p in docs]
        if not all(points):
            raise ValueError("empty training document")
        # Seed with representative points. Break farthest-first ties by local density.
        mass = Counter()
        for p in points:
            mass.update(p)
        rng = random.Random(seed)
        priority = [(_similarity(p, mass), rng.random()) for p in points]
        nearest = [0.0]*len(points)
        for _ in range(k):
            idx = min(range(len(points)), key=lambda i: (nearest[i], -priority[i][0], priority[i][1]))
            if nearest[idx] >= 1-1e-12:
                raise ValueError("too few distinct training vectors")
            # Include direct neighbors so zero-similarity ties do not absorb disconnected topics.
            local = Counter()
            for other in points:
                weight = _similarity(points[idx], other)
                if weight:
                    local.update({w: v*weight for w, v in other.items()})
            router.centers.append(_normalize(local))
            nearest = [max(old, _similarity(p, points[idx])) for p, old in zip(points, nearest)]

        last = None
        for _ in range(100):
            routes = list(map(router._route, points))
            if len(set(routes)) != k:
                raise ValueError("empty cluster")
            if routes == last:
                return router
            sums = [Counter() for _ in range(k)]
            for route, p in zip(routes, points):
                sums[route].update(p)
            router.centers = list(map(_normalize, sums))
            last = routes
        raise ValueError("spherical k-means did not converge")

    def predict(self, prompts):
        if not isinstance(prompts, (list, tuple)):
            raise ValueError("expected prompt list")
        return [self._route(self._vector(p)) for p in prompts]
