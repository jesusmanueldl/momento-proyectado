"""Pruebas de equivalencia, matemáticas, datos y resultados."""
import unittest
from experimento import (np, net, data, batches, astar, MULT, WD, TASKS, run)
from optimizador import MomentoProyectado, direccion


class Proyeccion(unittest.TestCase):
    def test_ejemplo(self):
        x = np.ones(2)
        for cortes, resultado in [((), [1.134, .405]), ((1,), [.81, .405])]:
            opt = MomentoProyectado(cortes, wd=0)
            opt.step(x, np.array([-4., 5.]), 0.)
            np.testing.assert_allclose(opt.step(x, x, .1), resultado)
            np.testing.assert_allclose(opt.velocity, [-2.6, 5.5])
            np.testing.assert_array_equal(x, [1., 1.])

    def test_identidad(self):
        rng = np.random.default_rng(128)
        partes = [slice(0,3), slice(3,8), slice(8,16)]
        for _ in range(500):
            g,v = rng.normal(size=(2,16))
            d1,m1 = direccion(g,v,[slice(None)])
            d4,m4 = direccion(g,v,partes)
            np.testing.assert_allclose(m1,m4)
            a = np.array([g[s]@v[s] for s in partes])
            ganancia = .81*min(np.maximum(a,0).sum(),np.maximum(-a,0).sum())
            self.assertAlmostEqual(g@(d4-d1),ganancia,places=11)
            for s in partes:
                self.assertGreaterEqual(g[s]@d4[s]+1.e-11,1.9*(g[s]@g[s]))

    def test_gradiente_nulo(self):
        x = np.ones(3)
        d,_ = direccion(np.zeros(3), x, [slice(None)])
        np.testing.assert_allclose(d, .81*x)

    def test_validacion(self):
        for cortes in [(1,1),(3,1),(0,),(-1,)]:
            with self.assertRaises(ValueError):
                MomentoProyectado(cortes)
        with self.assertRaises(ValueError):
            MomentoProyectado((3,)).step(np.ones(3),np.ones(3),.1)

    def test_capa_unica(self):
        rng = np.random.default_rng(28)
        g,v = rng.normal(size=(2,11))
        d,_ = direccion(g,v,[slice(None)])
        c = min(0.,(g@v)/(g@g))
        np.testing.assert_allclose(d,1.9*g+.81*(v-c*g))


class Experimentacion(unittest.TestCase):
    def test_pliegues(self):
        for task in TASKS:
            todos = []
            for fold in range(5):
                ds,(tr,va,ts) = data(task,fold)
                self.assertEqual(len(np.unique(np.r_[tr,va,ts])),len(tr)+len(va)+len(ts))
                todos.extend(ts)
            self.assertEqual(sorted(todos),list(range(len(tr)+len(va)+len(ts))))

    def test_sonda_disjunta(self):
        bs,p = batches((np.arange(108), np.arange(108)), 110, 240)
        for t,probe in p.items():
            for b in bs[t:t+2]:
                self.assertFalse(set(b[0]) & set(probe[0]))

    def test_gradientes(self):
        for task in ['Digits-MLP','Digits-CNN']:
            ds,_ = data(task,0)
            b = tuple(v[:10] for v in ds[0])
            fn = net.conv if task.endswith('CNN') else net.forward
            p = net.init(50)[0] if task.endswith('CNN') else net.initial(64,10,50)[0]
            g = fn(p,b,True)
            for j in np.random.default_rng(512).choice(len(p),40,replace=False):
                d = np.zeros_like(p)
                d[j] = 1.e-6
                exact = (np.mean(fn(p+d,b)[0])-np.mean(fn(p-d,b)[0]))/2.e-6
                self.assertAlmostEqual(exact,g[j],places=6)

    def test_estrella(self):
        ds,_ = data('Wine-MLP',0)
        bs,pr = batches(ds[0],110,20)
        p,m,_,_ = net.initial(13,3,110)
        g = net.forward(p,bs[0],True)
        _,_,value,i,_ = astar(p,m,g,bs[1],pr[0],.1,.08,False)
        oracle = []
        for a in MULT:
            opt = MomentoProyectado()
            w = opt.step(p,g,.1*a)
            first = net.forward(w,pr[0])[0]
            g2 = net.forward(w,bs[1],True)
            row = []
            for b in MULT:
                alt = MomentoProyectado()
                alt.step(p,g,0.)
                row.append(first+net.forward(alt.step(w,g2,.08*b),pr[0])[0])
            oracle.append(min(row))
        self.assertAlmostEqual(value,min(oracle),places=10)
        self.assertAlmostEqual(value,oracle[i],places=10)

    def test_determinismo(self):
        ds,_ = data('Digits-MLP',0)
        for name in ['V4.1','V4.4','Astar']:
            a = run(ds,name,110,.1,2,steps=30)
            b = run(ds,name,110,.1,2,steps=30)
            self.assertEqual(a['ce'],b['ce'])


if __name__=='__main__':
    unittest.main()
