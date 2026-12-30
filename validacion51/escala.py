"""Ejercicio de integración de cuatro pasos. No es una prueba de generalización."""
from .ensayo import execute, data, METHODS, torch, argparse, Path, save

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--width',type=int,default=1536)
    parser.add_argument('--out',type=Path,default=Path('replica/escala.csv'))
    args=parser.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error('Falta CUDA')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    ds,_=data('Digits-MLP',0)
    rows=[]
    for method in METHODS+('Enumerar',):
        step=execute(ds,method,713,.001 if method=='AdamW' else .03,1,4,args.width,args.device)
        print(method,step['parameters'],step['steps'],step['device'],step['peak_MiB'],flush=True)
        rows.append(dict(phase='val_smoke',fold=0,**step))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    save(args.out,rows)

