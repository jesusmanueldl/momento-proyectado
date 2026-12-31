"""Contraste independiente del motor JS con plan.buscar y las recurrencias de referencia."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
from jm_astar.plan import buscar

ROOT = Path(__file__).resolve().parents[1]
JS = """
const S=require('./docs/simulador/motor.js');
for(const seed of [0,3,32,999999])for(const rate of [.02,.12,.31,.5])for(const every of [5,10,20]){
  const r=S.simulate({seed,rate,every,linked:seed!==3,wd:seed===0?0:.005});
  const keys=r.decisions.map(d=>[d.best.i,d.best.j,d.completed,d.expanded]);
  console.log(JSON.stringify([r.cfg,S.world(seed),r.paths,keys]));
}
"""


def direction(g,v):
    memory = .9*v+g
    c = min(0, (v@g)/(g@g)) if g@g else 0.
    return g+.9*memory-.81*c*g, memory


def loss(x,y):
    return .045*x*x+.6*(y-.7*math.sin(1.1*x))**2


def grad(p, noise):
    x,y = p
    dy = 1.2*(y-.7*math.sin(1.1*x))
    return np.array([.09*x-.77*math.cos(1.1*x)*dy,dy])+noise


@unittest.skipUnless(shutil.which('node'), 'Se necesita Node.js para comparar con el navegador')
class Simulador(unittest.TestCase):
    def test_valle(self):
        cases = subprocess.check_output(['node','-e',JS], cwd=ROOT, text=True).splitlines()
        self.assertEqual(len(cases),48)
        for case in cases:
            cfg,world,paths,keys = json.loads(case)
            noise, probes = np.array(world['batch']),np.array(world['probe'])
            wd = cfg['wd']
            for name, path in paths.items():
                rate = cfg['adam'] if name=='ad' and not cfg['linked'] else cfg['rate']
                p = np.array([-4.6,2.1])
                v, s = np.zeros(2),np.zeros(2)
                points, velocities, losses = [p],[v],[loss(*p)]
                t = 0
                def lr(i):
                    return .5*rate*(1+math.cos(math.pi*i/60))
                while t<60:
                    g = grad(p,noise[t])
                    if name=='jm' and t%cfg['every']==0:
                        result = buscar(p,v,g,direction,lambda q: grad(q,noise[t+1]),
                                        lambda q: loss(*(q+probes[t])),lr(t),lr(t+1),wd)
                        self.assertEqual([result.i,result.j,result.rutas,result.ramas],
                                         keys[t//cfg['every']])
                        d,m = direction(g,v)
                        eta = lr(t)*(1,.5,2)[result.i]
                        q = p*(1-wd*eta)-eta*d
                        points.append(q)
                        velocities.append(m)
                        losses.append(loss(*q))
                        p,v = result.pesos,result.momento
                        t += 2
                    else:
                        if name=='ad':
                            v = .9*v+.1*g
                            s = .999*s+.001*g*g
                            d = (v/(1-.9**(t+1)))/(np.sqrt(s/(1-.999**(t+1)))+1e-8)
                        elif name=='ne':
                            v = .9*v+g
                            d = g+.9*v
                        else:
                            d,v = direction(g,v)
                        p = p*(1-lr(t)*wd)-lr(t)*d
                        t += 1
                    points.append(p)
                    velocities.append(v)
                    losses.append(loss(*p))
                for k,expected in [('p',points),('v',velocities),('loss',losses)]:
                    np.testing.assert_allclose([a[k] for a in path],expected,
                                               rtol=1e-9,atol=1e-10,err_msg=f'{cfg} {name} {k}')


if __name__=='__main__':
    unittest.main()
