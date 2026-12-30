"""Casos extremos, equivalencia con enumeración y memoria tras dos pasos."""
import unittest
from jm_astar.auditar import enumerar
from jm_astar.estudio import np, dir_global, data, simular
from jm_astar.plan import buscar
from experimento import run


class Poda(unittest.TestCase):
    def test_primera_rama_certifica(self):
        seen=[]
        def grad(w):
            seen.append(w)
            return 0.
        pick=buscar(1.,0.,1.,lambda g,v:(g,g),grad,lambda w:w*w, .1,.1,0.)
        self.assertEqual((pick.i,pick.j,pick.ramas,pick.rutas),(2,0,1,1))
        self.assertEqual(len(seen),1)

    def test_empate(self):
        r=buscar(0.,0.,1.,lambda g,v:(g,g),lambda w:1.,lambda w:2.,.1,.1)
        self.assertEqual((r.i,r.j,r.ramas,r.rutas),(0,0,1,1))

    def test_rebote(self):
        # La mejor primera rama llega al cero, pero su continuación es mala.
        x=buscar(2.,0.,1.,lambda g,v:(g,g),lambda w:20. if w==0 else 1.,
                 lambda w:w*w,1.,1.,0.)
        self.assertEqual((x.inicial,x.i,x.j),(2,0,0))
        self.assertEqual(x.pesos,0.)

    def test_invalido(self):
        for val in (float('nan'),float('inf'),-.001):
            with self.assertRaises(ValueError):
                buscar(1.,0.,1.,lambda g,v:(g,g),lambda w:1.,lambda w:val,.1,.2)

    def test_oraculo(self):
        rng=np.random.default_rng(782)
        for _ in range(120):
            p,v,g,target=rng.normal(size=(4,11))
            args=p,v,g,dir_global,lambda w:w-target,lambda w:float(w@w),*rng.uniform(0,2,2),.01
            before=[t.copy() for t in (p,v,g)]
            r=buscar(*args)
            key,z,u,_=enumerar(*args)
            self.assertEqual((r.i,r.j),key[2:])
            self.assertEqual(r.coste,key[0])
            np.testing.assert_array_equal(r.pesos,z)
            np.testing.assert_array_equal(r.momento,u)
            for a,b in zip(before,(p,v,g)):
                np.testing.assert_array_equal(a,b)

    def test_adamw(self):
        ds,_=data('Digits-MLP',0)
        self.assertAlmostEqual(simular(ds,'AdamW',820,.01,2)['ce'],
                               run(ds,'AdamW',820,.01,2)['ce'],places=12)


if __name__=='__main__':
    unittest.main()
