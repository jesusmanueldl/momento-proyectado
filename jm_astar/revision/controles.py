"""Nesterov y control con ajuste propio. Usar desde la raíz del repositorio."""
from ..estudio import (np, data, guardar, OTHER, N, argparse, Path, csv, gzip,
                       ProcessPoolExecutor)
from ..activacion.ensayo import dataset
from experimento import run

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("replica/revision")
TASKS = [('activacion', 'MNIST5k'), ('activacion', 'Digits'),
         ('inicial', 'Digits-CNN'), ('inicial', 'Digits-MLP')]


def load(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def seeds(study):
    if study == 'activacion':
        return (910, 911), range(920, 930)
    return (810, 811), range(820, 825)


def projected_rate(task, fold):
    records = load(ROOT/'activacion/datos/steps.csv.gz')
    rates = {float(r['lr']) for r in records if r['phase']=='test' and
             r['method']=='SinBusqueda' and r['task']==task and int(r['fold'])==fold}
    assert len(rates)==1
    return rates.pop()


def job(args):
    study, task, fold = args
    active = study == 'activacion'
    ds = dataset(task, fold) if active else data(task, fold)[0]
    val, test = seeds(study)
    rows = []
    for name in (['Nesterov'] if active else ['Nesterov','SinBusqueda']):
        def trial(stage, phase, seed, rate, selection='propia'):
            result = run(ds, 'Nesterov' if name=='Nesterov' else 'V4.1',
                         seed, rate, 1 if phase=='val' else 2)
            assert result['steps']==N and np.isfinite(result['ce'])
            rows.append(dict(study=stage, task=task, fold=fold, method=name,
                             selection=selection, phase=phase, seed=seed, lr=rate,
                             steps=N, acc=result['acc'], ce=result['ce']))
            return result['ce']

        scores = [(np.mean([trial(study, 'val', s, r) for s in val]), r) for r in OTHER]
        best = min(scores)[1]
        for s in test:
            trial(study, 'test', s, best)
        if active:
            shared = projected_rate(task, fold)
            if shared != best:
                for s in test:
                    trial(study, 'test', s, shared, 'proyectada')
        elif task == 'Digits-CNN':
            for s in range(830, 840):
                trial('replica', 'test', s, best)
    print(study, task, fold, len(rows), flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(study, task, fold) for study, task in TASKS for fold in range(5)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [r for group in pool.map(job, jobs) for r in group]
    guardar(args.out/'controles.csv.gz', rows)
