import unittest
from v5.estudio import np, datos, run, JMProMo
from experimento import direccion, run as original
from jm_promo import componentes


class PruebasJM(unittest.TestCase):
    def test_normas_memoria(self):
        rng = np.random.default_rng(54)
        bloques = [slice(0,3),slice(3,12),slice(12,20)]
        for _ in range(300):
            g,v = rng.normal(size=(2,20))
            a,b,s,m = componentes(g,v,bloques,.9)
            global_,mem = direccion(g,v,[slice(None)])
            local,_ = direccion(g,v,bloques)
            np.testing.assert_allclose(a,global_)
            np.testing.assert_allclose(m,mem)
            ng,nl = np.linalg.norm(global_),np.linalg.norm(local)
            np.testing.assert_allclose(b,local*ng/nl)
            np.testing.assert_allclose(s,global_*nl/ng)
            self.assertGreater(g@b,0)

    def test_cota_angular(self):
        rng=np.random.default_rng(951)
        blocks=(slice(0,2),slice(2,6),slice(6,None))
        for mu in (0.,.5,.9,.999):
            for _ in range(500):
                g,v=rng.normal(size=(2,13))
                v *= 10**rng.uniform(-3,3)
                a,b,_,_=componentes(g,v,blocks,mu)
                l,_=direccion(g,v,blocks,mu)
                delta=g@(l-a)
                s=a@a
                q=g@a
                z=2*(1+mu)*delta+s-l@l
                bound=2*delta*(s/q-(1+mu))+s*(delta/q)**2+z
                self.assertGreaterEqual(g@(b-a),-1.e-9)
                self.assertGreaterEqual(z,-1.e-8)
                self.assertAlmostEqual((g@l/q)**2*s-l@l,bound,delta=1.e-7*max(1,s))

    def test_temporal(self):
        x = np.ones(2)
        for signo in (-1,1):
            opt=JMProMo((1,),wd=0)
            opt.step(x,np.array([-4.,5.]),0.)
            w=opt.step(x,x,.1)
            np.testing.assert_allclose(w,[1.134,.405])
            self.assertEqual(opt.score,0)
            self.assertEqual(opt.locales,0)
            signal=opt.pendiente.copy()
            opt.step(w,signo*signal,.1)
            self.assertAlmostEqual(opt.score,.1*signo)
            self.assertEqual(opt.observaciones,1)
            opt.reset()
            self.assertEqual(opt.oportunidades,0)
            self.assertIsNone(opt.pendiente)

    def test_una_capa(self):
        rng=np.random.default_rng(211)
        x=np.zeros(10)
        for modo in JMProMo.modos:
            opt=JMProMo((),modo=modo,wd=0)
            v=np.zeros_like(x)
            for _ in range(20):
                g=rng.normal(size=x.shape)
                d,v=direccion(g,v,(slice(None),))
                np.testing.assert_allclose(opt.step(x,g,.1),x-.1*d,atol=1e-14)

    def test_nulo_y_tipos(self):
        for dtype in (np.float32,np.float64):
            x=np.zeros(2,dtype=dtype)
            opt=JMProMo((1,))
            np.testing.assert_array_equal(opt.step(x,x,.1),x)
            self.assertEqual(opt.velocity.dtype,dtype)
            with self.assertRaises(ValueError):
                opt.step(x,x,-1)
        with self.assertRaises(ValueError):
            JMProMo((2,1))
        with self.assertRaises(ValueError):
            JMProMo((1,),modo='error')

    def test_contaminacion(self):
        for fold in range(5):
            a,ia=datos('Digits-MLP',fold)
            b,ib=datos('Ruido-MLP',fold)
            for i in range(3):
                np.testing.assert_array_equal(ia[i],ib[i])
                np.testing.assert_array_equal(a[i][0],b[i][0])
                changed=int((a[i][1]!=b[i][1]).sum())
                self.assertEqual(changed,round(.2*len(a[i][1])) if i==0 else 0)

    def test_referencia(self):
        ds,_=datos('Digits-CNN',2)
        for method in ('V4.1','V4.4','AdamW','Nesterov','Astar'):
            args=(ds,method,210,.1,2,False,45)
            a,b=run(*args),original(*args)
            for key in ('acc','ce','steps','f1','changes','decisions'):
                self.assertEqual(a[key],b[key])

    def test_alterno(self):
        ds,_=datos('Lunas-MLP',1)
        d=run(ds,'Alterno',210,.3,2)
        self.assertGreater(d['opportunities'],0)
        self.assertEqual(d['local'],(d['opportunities']+1)//2)


if __name__=='__main__':
    unittest.main()
