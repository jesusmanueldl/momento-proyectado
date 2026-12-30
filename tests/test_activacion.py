"""Controles estructurales de la activación y su simulación contrafactual."""
import unittest
from jm_astar.activacion.ensayo import (np, N, indices, window, train,
                                        dataset, METHODS, immediate, dir_global, WD)
from jm_astar.activacion.auditar import paired
from jm_astar.estudio import simular
from experimento import batches


class Activacion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = dataset('Digits', 1)
        cls.ids = indices(len(cls.ds[0][1]), 920, N)

    def test_calendario(self):
        p = np.array([1., 0.])
        q = np.array([0., 1.])
        for g in (p, q, -p):
            self.assertEqual(window('Conflicto', 0, g, p, None), 0)
        for g, when in ((p, 60), (q, 60), (-p, 40)):
            self.assertEqual(window('Conflicto', 40, g, p, None), when)
            self.assertEqual(window('Azar', 40, g, p, [0, 1]), 60)
            self.assertEqual(window('Azar', 40, g, p, [1, 0]), 40)

    def test_sonda_y_lotes(self):
        ids, probes, _ = self.ids
        train_data = self.ds[0]
        before, before_probes = batches(train_data, 920, N)
        for t, ix in enumerate(ids):
            np.testing.assert_array_equal(before[t][0], train_data[0][ix])
        for t, ix in probes.items():
            self.assertFalse(np.intersect1d(ix, ids[t:t+2]).size)
            self.assertEqual(len(set(ix)), 24)
            np.testing.assert_array_equal(before_probes[t][0], train_data[0][ix])

    def test_referencia(self):
        for name, old in [('Periodica', 'JM-ProMo A*'), ('AdamW', 'AdamW')]:
            out = train('Digits', self.ds, self.ids, name, 920, .1, 1)
            base = simular(self.ds, old, 920, .1, 1)
            for key in ('acc', 'ce'):
                self.assertAlmostEqual(out[key], base[key], places=10)

    def test_cupo_y_repeticion(self):
        states = {}
        def hold(t, p, v, when):
            states[t] = p.copy(), v.copy(), when
        for m in METHODS:
            expected = {'Periodica':12,'AdamW':0,'SinBusqueda':0}.get(m,6)
            out = train('Digits',self.ds,self.ids,m,920,.3,1,
                        observe=hold if m=='Conflicto' else None)
            self.assertEqual(out['steps'], N)
            self.assertEqual(out['plans'], expected)
            if m=='DosInmediatas':
                self.assertEqual(out['probes'],36)
        results = list(paired('Digits',self.ds,self.ids,.3,states))
        self.assertEqual(len(results),5)
        for row in results:
            a, b = row['early_ce'],row['late_ce']
            realized = a if row['conflict'] else b
            self.assertAlmostEqual(row['gain'],(a+b)/2-realized)

    def test_inmediata(self):
        w, v, g = np.array([1.]), np.array([0.]), np.array([1.])
        best, velocity = immediate(w,v,g,lambda p:float(p@p),.1)
        d, state = dir_global(g,v)
        np.testing.assert_array_equal(best,(1-.2*WD)*w-.2*d)
        np.testing.assert_array_equal(state,velocity)

    def test_valor_frecuencia(self):
        c = np.array([0,1,1,1])
        benefit = np.array([-.003,.02,.012,-.01])
        signal = ((c-c.mean())*benefit).mean()
        timing = (c.mean()-.5)*benefit.mean()
        self.assertAlmostEqual(signal+timing, ((c-.5)*benefit).mean())
        shuffled = [np.roll(c,i) for i in range(len(c))]
        expected = np.mean([np.mean((c-alt)*benefit) for alt in shuffled])
        self.assertAlmostEqual(signal, expected)


if __name__ == '__main__':
    unittest.main()
