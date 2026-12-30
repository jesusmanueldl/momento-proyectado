"""Validar el protocolo, contrastes por pliegue y utilidad local de la señal."""
from .ensayo import np, ADAM, OTHER, METHODS, MS, N, SEEDS, OUT, argparse, Path
import pandas as pd

KEY = ['task', 'budget', 'fold', 'method']
TARGET = 'Conflicto'
METRICS = ['acc', 'ce', 'cpu_ms', 'steps', 'plans', 'early', 'extra_grad', 'probes']


def read(folder):
    runs = []
    for mode in ('cpu', 'steps'):
        d = pd.read_csv(folder/(mode+'.csv.gz'), float_precision='round_trip')
        assert len(d) == 1440 and set(d.budget) == {mode}
        assert set(d.method) == set(METHODS) and set(d.task) == set(MS)
        assert set(d.fold) == set(range(5))
        assert np.isfinite(d[METRICS]).all().all() and d.acc.between(0, 1).all()
        assert (d.ce >= 0).all() and (d.early <= d.plans).all()
        assert not d.duplicated(KEY+['seed','lr']).any()
        if mode == 'steps':
            assert (d.steps == N).all()
            assert (d.plans == d.method.map({m:(12 if m == 'Periodica' else
                        0 if m in ('AdamW','SinBusqueda') else 6) for m in METHODS})).all()
        else:
            assert (d.cpu_ms >= d.task.map(MS)).all()
            assert (d.steps%20 != 1).all()
        assert (d.extra_grad.between(0, 2*d.plans)).all()
        assert d.probes.between(4*d.plans, 12*d.plans).all()
        assert (d.groupby(KEY).size() == 24).all()
        for key, group in d.groupby(KEY):
            val = group[group.phase == 'val']
            test = group[group.phase == 'test']
            assert len(val) == 14 and set(val.seed) == {910, 911}
            assert set(val.lr) == set(ADAM if key[-1] == 'AdamW' else OTHER)
            assert len(test) == 10 and set(test.seed) == set(SEEDS)
            assert set(test.lr) == {val.groupby('lr').ce.mean().idxmin()}
        runs.append(d[d.phase == 'test'])
    original = pd.concat(runs, ignore_index=True)
    serial = pd.read_csv(folder/'serie.csv.gz', float_precision='round_trip')
    assert set(serial.budget)=={'serie'} and set(serial.phase)=={'test'}
    assert (serial.cpu_ms >= serial.task.map(MS)).all()
    assert np.isfinite(serial[METRICS]).all().all()
    unique = ['task','fold','method','seed','lr']
    baseline = original[original.budget=='cpu']
    assert len(serial)==len(serial.merge(baseline[unique],on=unique,validate='one_to_one'))==600
    return pd.concat([original,serial], ignore_index=True)


def compare(data):
    avg = data.groupby(KEY)[METRICS+['lr']].mean()
    groups = ['task', 'budget', 'method']
    summary = avg.groupby(groups)[METRICS].mean()
    dif = []
    for m in METHODS:
        if m == TARGET:
            continue
        by_method = avg.xs(TARGET, level='method')-avg.xs(m, level='method')
        by_method['pp'] = 100*by_method.pop('acc')
        dif.append(by_method.drop(columns='lr').assign(reference=m))
    pairs = pd.concat(dif).reset_index()
    contrasts = pairs.groupby(['task','budget','reference']).agg(
        pp=('pp','mean'), wins=('pp',lambda x: (x>1e-10).sum()),
        low=('pp','min'), high=('pp','max'), delta_ce=('ce','mean'),
        delta_ms=('cpu_ms','mean'), delta_steps=('steps','mean'))
    contrasts['pass_rule'] = ((contrasts.pp>=.20-1e-12) & (contrasts.wins>=4)
                              & (contrasts.delta_ce<=0))
    return summary, pairs, contrasts


def diagnostics(folder, data):
    k = ['task','fold','seed']
    d = pd.read_csv(folder/'bloques.csv.gz', float_precision='round_trip')
    candidate = data[(data.method==TARGET) & (data.budget=='steps')]
    assert len(d)==500 and not d.duplicated(k+['t']).any()
    assert set(d.t)==set(range(40,N,40)) and (d.groupby(k).size()==5).all()
    assert len(d.merge(candidate[k+['lr']], on=k+['lr'], validate='many_to_one'))==500
    assert (d.conflict==(d['dot']<0)).all()
    assert (d.groupby(k).conflict.sum()+1 == candidate.set_index(k).early.sort_index()).all()
    np.testing.assert_allclose(d.benefit,d.late_ce-d.early_ce)
    np.testing.assert_allclose(d.gain,(d.conflict-.5)*d.benefit)
    d['correct'] = (d.gain>0).astype(int)
    d['tie'] = (d.gain==0).astype(int)
    # Control exploratorio de frecuencia. Permutar decisiones entre semillas
    # del mismo pliegue y paso conserva el número exacto de búsquedas tempranas.
    p = d.groupby(['task','fold','t']).conflict.transform('mean')
    d['matched'] = (d.conflict-p)*d.benefit
    d['timing'] = (p-.5)*d.benefit
    np.testing.assert_allclose(d.gain,d.matched+d.timing,atol=1e-14)
    def regroup(keys):
        return d.groupby(keys).agg(n=('gain','size'),early=('conflict','sum'),
            right=('correct','sum'),ties=('tie','sum'),mean_B=('benefit','mean'),
            gain=('gain','mean'),matched=('matched','mean'),timing=('timing','mean'))
    for label, keys in [('senal',['task','conflict']),('bloques_pliegues',['task','fold']),
                        ('posicion',['task','t']),('diagnostico',['task'])]:
        table = regroup(keys)
        table.to_csv(folder/(label+'.csv'))
        print(table.to_string())
    bounds = []
    for task, sub in d.groupby('task'):
        signal = sub.groupby('conflict').benefit.mean()
        best_static = abs(sub.benefit.mean())/2
        best_bit = sub.groupby('conflict').benefit.sum().abs().sum()/(2*len(sub))
        oracle = sub.benefit.abs().mean()/2
        actual = sub.gain.mean()
        regret = sub.loc[sub.gain<0,'benefit'].abs().sum()/len(sub)
        np.testing.assert_allclose(oracle-actual,regret,atol=1e-14)
        assert actual <= best_bit+1e-12 and best_static<=best_bit+1e-12<=oracle+2e-12
        bounds.append(dict(task=task, observed=actual,best_constant=best_static,
                           best_binary=best_bit,binary_added=0. if abs(best_bit-best_static)<1e-15 else best_bit-best_static,
                           oracle=oracle, regret=regret,
                           mean_B0=signal.get(0,np.nan),mean_B1=signal.get(1,np.nan)))
    table = pd.DataFrame(bounds)
    print(table.to_string(index=False))
    table.to_csv(folder/'limites.csv',index=False)
    # Sensibilidad exploratoria. Retirar un pliegue completo cada vez.
    omissions = []
    for (task, sub) in d.groupby('task'):
        for fold in range(5):
            remaining = sub[sub.fold!=fold]
            b = remaining.groupby('conflict').benefit.mean()
            b0, b1 = b.get(0,np.nan), b.get(1,np.nan)
            omissions.append(dict(task=task,omit=fold,mean_B0=b0,mean_B1=b1,
                                  favors_rule=bool(b0<0<b1)))
    pd.DataFrame(omissions).to_csv(folder/'omisiones.csv',index=False)
    return d


def report(folder):
    data = read(folder)
    summary, pairs, contrasts = compare(data)
    data.groupby(KEY).agg(rate=('lr','first'),acc=('acc','mean'),ce=('ce','mean'),
        min_steps=('steps','min'),mean_steps=('steps','mean'),max_steps=('steps','max'),
        avg_ms=('cpu_ms','mean'),mean_plans=('plans','mean')).to_csv(folder/'detalle.csv')
    summary.to_csv(folder/'resumen.csv')
    pairs.to_csv(folder/'pliegues.csv',index=False)
    contrasts.to_csv(folder/'contrastes.csv')
    print(summary.round(6).to_string())
    print(contrasts.round(6).to_string())
    blocks = diagnostics(folder,data)
    criteria = contrasts.loc[('MNIST5k','cpu')]
    checks = [bool(criteria.loc[m,'pass_rule']) for m in ['AdamW','Periodica','Azar']]
    for task in MS:
        s = summary.loc[(task,'steps')]
        checks.append(s.loc[TARGET,'plans'] <= .60*s.loc['Periodica','plans'])
    checks.append(contrasts.loc[('Digits','cpu','Periodica'),'pp']>=-.10-1e-12)
    print('Criterios de adopción',checks,'Adoptar',all(checks))
    from .figura import draw
    draw(folder,pairs,blocks)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, default=OUT)
    report(cli.parse_args().out)
