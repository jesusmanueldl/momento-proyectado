"""Pruebas de la cota, los desempates, las mallas y los límites de exclusión."""
import unittest
from fractions import Fraction as Q
from itertools import permutations, product
from random import Random
from jm_astar.teoria.arbol import buscar, cota, minimos


def reference(values, sizes, weights):
    def key(path):
        xs = [values[path[:i+1]] for i in range(len(path))]
        cost = 0
        for j, w in enumerate(weights):
            cost += w*max(xs[:j+1])
        return cost, xs[0], path
    return min(key(path) for path in product(*map(range,sizes)))


class Horizonte(unittest.TestCase):
    def test_oraculo_ponderado(self):
        rng = Random(45678)
        for trial in range(240):
            h = trial%6+1
            sizes = [rng.randint(1,4) for _ in range(h)]
            weights = [rng.choice([.5,1,2,3.1]) for _ in range(h)]
            values = {path: (rng.randrange(4) if trial%3 else rng.random())
                      for k in range(1,h+1) for path in product(*map(range,sizes[:k]))}
            expected = reference(values,sizes,weights)
            asked = []
            def query(p):
                asked.append(p)
                return values[p]
            got = buscar(query,sizes,weights)
            self.assertEqual((got.coste,got.ruta),(expected[0],expected[2]))
            self.assertEqual(got.consultas,len(set(asked)))
            self.assertEqual(got.hojas,sum(len(p)==h for p in asked))
            self.assertEqual(got.expansiones,len({p[:-1] for p in asked}))

    def test_cota_monotona_y_alcanzable(self):
        for x in range(7):
            cost = cota(6,4,[3,2,1])
            child = cota(6+3*max(4,x),max(4,x),[2,1])
            self.assertEqual(child-cost,6*max(0,x-4))

    def test_exclusion_terminal(self):
        # Para cada permutación, todo mínimo nuevo puede ganar con un perfil
        # convexo adecuado y ningún otro gana sobre los perfiles de prueba.
        for a in permutations((1,2,3,4,5)):
            possible = set()
            for r in a:
                for fn in (lambda x:max(0,x-r)**2,lambda x:(x-r)**2):
                    winner = min(range(5),key=lambda j:max(fn(0),fn(a[j])))
                    possible.add(winner)
            self.assertEqual(possible,set(minimos(a)))

    def test_interior_con_momento(self):
        # Aritmética racional. Sonda x², v0=0, x0=1, mu=9/10, wd=0.
        factors = (1,Q(1,2),2)
        def loss(path):
            x,v = Q(1), Q(0)
            mu = Q(9,10)
            for t,j in enumerate(path):
                g = (x-1,5*x/19,(x-15)/19)[t]
                c = min(0,v/g) if g else 0
                v = mu*v+g
                x -= factors[j]*(g+mu*v-mu**2*c*g)
            return x*x
        opt = buscar(loss,[3,3,3])
        self.assertEqual(opt.ruta,(0,2,1))
        self.assertEqual(opt.coste,3)
        limited = buscar(loss,[3,2,2])
        self.assertEqual(limited.coste,2+Q(49,40)**2)
        self.assertGreater(limited.coste,opt.coste)

    def test_limites_de_sensibilidad(self):
        for peak, alpha in product((0,1,2,5),(Q(0),Q(1,4),Q(1))):
            def score(x):
                return (1-alpha)*max(peak,x)+alpha*x
            self.assertEqual(score(0),(1-alpha)*peak)
            self.assertEqual(score(peak),peak)
            for x in range(1,peak+1):
                self.assertEqual(score(x)-score(x-1),alpha)

    def test_no_asumir_cuasiconvexidad(self):
        # Rama única en el primer paso. Duplicar sí puede ganar al final.
        f = lambda path: 30 if len(path)==1 else (38,34,31)[path[-1]]
        self.assertEqual(buscar(f,[1,3]).ruta,(0,2))
        self.assertEqual(minimos((1,.5,2,.25,4)),(0,1,3))

    def test_casos_limite(self):
        self.assertEqual(buscar(lambda p:0,[3]*5).ruta,(0,)*5)
        self.assertEqual(buscar(lambda p:0,[3]*5).hojas,1)
        for sizes,weights in [([],[]),([0],[1]),([1],[0]),([1,2],[1])]:
            with self.assertRaises(ValueError):
                buscar(lambda p:1,sizes,weights)
        for bad in (float("nan"),float("inf"),-1):
            with self.assertRaises(ValueError):
                buscar(lambda p:bad,[3])
            with self.assertRaises(ValueError):
                minimos((1,bad))


if __name__=='__main__':
    unittest.main()
