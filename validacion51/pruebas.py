"""Pruebas opcionales que requieren PyTorch. Desde la raíz, python -m validacion51.pruebas."""
import unittest
import copy
from .ensayo import network, plan, torch, np, nn, F, JMProMoTorch
from jm_promo import JMProMo
from optimizador import MomentoProyectado


class Paridad(unittest.TestCase):
    def test_trayectoria(self):
        torch.set_num_threads(1)
        for dtype in (torch.float64,torch.float32):
            for version in ('4.1','5.0','5.1'):
                torch.manual_seed(90)
                net=network(8).to(dtype=dtype)
                opt=JMProMoTorch(net,version=version)
                ref=(MomentoProyectado() if version=='4.1' else
                     JMProMo(np.cumsum(opt.sizes)[:-1],modo='V'+version))
                vec=lambda:nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
                x=vec().copy()
                for i in range(40):
                    for p in net.parameters():
                        p.grad=torch.randn_like(p)
                    g=nn.utils.parameters_to_vector([p.grad for p in net.parameters()]).numpy()
                    x=ref.step(x,g,lr=.1)
                    opt.step()
                    tol=1.e-11 if dtype==torch.float64 else 2.e-5
                    np.testing.assert_allclose(vec(),x,rtol=tol,atol=tol)

    def test_orden(self):
        torch.manual_seed(420)
        net=network(24).double()
        opt=JMProMoTorch(net,version='4.1')
        def batch(n):
            return torch.randn(n,64,dtype=torch.float64),torch.randint(0,10,(n,))
        for _ in range(30):
            opt.zero_grad()
            x,y=batch(64)
            F.cross_entropy(net(x),y).backward()
            args=net,opt,batch(64),batch(24),.1,.09
            before=nn.utils.parameters_to_vector(net.parameters()).clone()
            i,c,_=plan(*args,'Astar')
            j,d,_=plan(*args,'Enumerar')
            self.assertAlmostEqual(c,d,places=11)
            self.assertEqual(i,j)
            torch.testing.assert_close(before,nn.utils.parameters_to_vector(net.parameters()))
            opt.step()

    def test_guardar(self):
        torch.manual_seed(411)
        a=network(12)
        opt=JMProMoTorch(a)
        for _ in range(4):
            for p in a.parameters():
                p.grad=torch.randn_like(p)
            opt.step()
        b=copy.deepcopy(a)
        clone=JMProMoTorch(b)
        clone.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p,q in zip(a.parameters(),b.parameters()):
            q.grad=p.grad=torch.randn_like(p)
        opt.step()
        clone.step()
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p,q)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()

