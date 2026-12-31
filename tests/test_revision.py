"""Revisión del coste y control independiente de Nesterov."""
import unittest
from itertools import product
from tempfile import TemporaryDirectory
from jm_astar.revision.controles import ROOT, Path, np, data, run, N
from jm_astar.revision.analizar import gather, compare, load
from jm_astar.revision.coste import tie
from jm_astar.estudio import batches, math, net, WD


class Revision(unittest.TestCase):
    def test_saturacion(self):
        self.assertEqual(tie(.30, [.29, .15, .01]), (0, 2, 3))
        self.assertEqual(tie(.30, [.32, .25, .22]), (1, 2, 2))
        self.assertEqual(tie(.30, [.38, .34, .31]), (2, 2, 1))

    def test_condicion_para_duplicar(self):
        for base, full, half, double in product(range(6),repeat=4):
            old, alt, _ = tie(base, [full,half,double])
            self.assertEqual(old==2, max(base,double)<min(full,half))
            self.assertEqual([full,half,double][alt],min(full,half,double))
            if old==2:
                self.assertGreater(full,(base+double)/2)

    def test_nesterov(self):
        ds,_ = data('Digits-CNN',0)
        seed = 920
        w,v,_ = net.init(seed)
        rate = .6
        for t,b in enumerate(batches(ds[0],seed,N)[0]):
            lr = rate*.5*(1+math.cos(math.pi*t/N))
            g = net.conv(w,b,True)
            v = .9*v+g
            w = (1-lr*WD)*w-lr*(g+.9*v)
        ce, pred = net.conv(w,ds[2])
        record = run(ds,'Nesterov',seed,rate,2)
        self.assertAlmostEqual(ce.mean(),record['ce'],places=12)
        self.assertEqual(float((pred==ds[2][1]).mean()),record['acc'])

    def test_solapamiento_nesterov(self):
        def by_key(path):
            return {(r['task'],r['fold'],r['phase'],r['seed'],float(r['lr'])):r
                    for r in load(ROOT/path)
                    if r['method']=='Nesterov' and r.get('budget','steps')=='steps'
                    and r.get('study','activacion')=='activacion' and r.get('selection','propia')=='propia'}
        new = by_key('revision/datos/controles.csv.gz')
        previous = by_key('comparacion/datos/corridas.csv.gz')
        self.assertEqual(len(new),240)
        self.assertEqual(new.keys(),previous.keys())
        for key in new:
            for metric in ('acc','ce'):
                self.assertAlmostEqual(float(new[key][metric]),float(previous[key][metric]),delta=1e-12)

    def test_datos_y_tablas(self):
        folder = ROOT/'revision/datos'
        obs = gather(folder)
        with TemporaryDirectory() as new:
            compare(Path(new),obs)
            for name in ('resumen.csv','pliegues.csv','contrastes.csv'):
                a, b = load(folder/name),load(Path(new)/name)
                self.assertEqual(len(a),len(b))
                for r,s in zip(a,b):
                    for key in r:
                        if key in ('study','task','method','reference'):
                            self.assertEqual(r[key],s[key])
                        else:
                            self.assertAlmostEqual(float(r[key]),float(s[key]),places=10)
        audit = load(folder/'coste.csv.gz')
        self.assertEqual(len(audit),600)
        self.assertEqual(sum(r['second']=='2' for r in audit),0)
        self.assertEqual(sum(r['second_by_loss']=='2' for r in audit),156)
        self.assertEqual(sum(r['second']!=r['second_by_loss'] for r in audit),189)


if __name__ == '__main__':
    unittest.main()
