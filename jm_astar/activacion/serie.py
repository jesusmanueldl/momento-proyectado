"""Sensibilidad posterior al entorno. Un proceso, sin cambiar tasas ni semillas."""
from .ensayo import (np, SEEDS, MS, METHODS, dataset, train, indices, guardar,
                     Path, OUT, argparse, gzip, csv)


def serial(folder):
    with gzip.open(folder/'cpu.csv.gz','rt',encoding='utf8') as f:
        tests = [r for r in csv.DictReader(f) if r['phase']=='test']
    rates = {(r['task'],int(r['fold']),r['method']):float(r['lr']) for r in tests}
    assert len(rates)==60
    order = [(task,fold) for task in MS for fold in range(5)]
    rng = np.random.default_rng(910213)
    rng.shuffle(order)
    records = []
    for task, fold in order:
        ds = dataset(task,fold)
        for s in SEEDS:
            ids = indices(len(ds[0][1]),s,4000)
            for m in rng.permutation(METHODS).tolist():
                result = train(task,ds,ids,m,s,rates[task,fold,m],2,True)
                records.append(dict(task=task,budget='serie',fold=fold,phase='test',**result))
        print('serie',task,fold,flush=True)
    guardar(folder/'serie.csv.gz',records)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, default=OUT)
    serial(cli.parse_args().out)
