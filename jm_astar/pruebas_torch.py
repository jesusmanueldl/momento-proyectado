"""Pruebas adicionales con PyTorch, fuera de las dependencias del estudio NumPy."""
from copy import deepcopy
import unittest
import torch
from torch import nn
from .torch_opt import JMProMoAStar


def grad(net, opt, batch):
    opt.zero_grad(set_to_none=True)
    x, y = batch
    nn.functional.cross_entropy(net(x), y).backward()


def state(net, opt):
    params = list(net.parameters())
    return nn.utils.parameters_to_vector(params), opt.state[params[0]]['velocity']


class Par(unittest.TestCase):
    def test_nueve_rutas(self):
        torch.set_num_threads(1)
        for seed in range(10):
            torch.manual_seed(8300 + seed)
            net = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)).double()
            opt = JMProMoAStar(net, lr=.3)
            a, b, probe, c = [(torch.randn(9, 4, dtype=torch.double), torch.randint(3, (9,)))
                              for _ in range(4)]
            grad(net, opt, c)
            opt.step()  # Momento inicial distinto de cero.
            def loss(m):
                with torch.no_grad():
                    return nn.functional.cross_entropy(m(probe[0]), probe[1]).item()
            best = None
            for i, u in enumerate((1, .5, 2)):
                for j, v in enumerate((1, .5, 2)):
                    m = deepcopy(net)
                    o = JMProMoAStar(m)
                    o.load_state_dict(deepcopy(opt.state_dict()))
                    o.param_groups[0]['lr'] = .3 * u
                    grad(m, o, a)
                    o.step()
                    first = loss(m)
                    o.param_groups[0]['lr'] = .12 * v
                    grad(m, o, b)
                    o.step()
                    key = (first + max(first, loss(m)), first, i, j)
                    if best is None or key < best:
                        best, ref, refopt = key, m, o
            grad(net, opt, a)
            pick = opt.step_pair(b, probe, .12)
            self.assertEqual((pick['first'], pick['second']), best[2:])
            self.assertAlmostEqual(pick['cost'], best[0], places=11)
            for e, f in zip(state(net, opt), state(ref, refopt)):
                torch.testing.assert_close(e, f, rtol=0, atol=1e-10)
            for m, o in ((net, opt), (ref, refopt)):
                o.param_groups[0]['lr'] = .07
                grad(m, o, c)
                o.step()
            for e, f in zip(state(net, opt), state(ref, refopt)):
                torch.testing.assert_close(e, f, rtol=0, atol=1e-10)

    def test_rechazos(self):
        for layer in (nn.Dropout(.3), nn.BatchNorm1d(3)):
            with self.assertRaises(ValueError):
                JMProMoAStar(nn.Sequential(nn.Linear(4, 3), layer))
        with self.assertRaises(ValueError):
            JMProMoAStar(nn.Linear(4, 3)).step()


if __name__ == '__main__':
    unittest.main()
