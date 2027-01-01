'use strict';
const assert=require('node:assert/strict');
const S=require('../docs/simulador/motor.js');
let trials=0,count=0,multiple=0;
for(const [scene,{f,grad}] of Object.entries(S.scenes)){
  for(const [x,y] of [[0,0],[-2.4,1.4],[4,.9],S.start]){
    const h=1e-5, [a,b]=grad(x,y);
    assert(Math.abs((f(x+h,y)-f(x-h,y))/(2*h)-a)<1e-8);
    assert(Math.abs((f(x,y+h)-f(x,y-h))/(2*h)-b)<1e-8);
  }
  for(const every of [5,10,20])for(const rate of [.02,.12,.25,.38,.5]){
    for(const wd of [0,.0005,.005,.01])for(let seed=0;seed<20;seed++){
      const r=S.simulate({scene,every,rate,wd,seed});
      trials++;
      assert.equal(r.decisions.length,S.N/every);
      for(const path of Object.values(r.paths)){
        assert.equal(path.length,S.N+1);
        for(const a of path)assert(Number.isFinite(a.loss)&&a.loss>=0);
        for(let t=1;t<path.length;t++){
          const step=path[t],prior=path[t-1];
          for(let k=0;k<2;k++){
            assert.equal(step.p[k],(1-step.lr*wd)*prior.p[k]-step.lr*step.d[k]);
          }
        }
      }
      for(const d of r.decisions){
        count++;multiple+=Number(d.expanded>1);
        const win=d.all.reduce((a,b)=>a.key[0]<b.key[0]||
          (a.key[0]===b.key[0]&&a.key[1]<=b.key[1])?a:b);
        assert.deepEqual(win,d.best);
        assert.equal(d.all.length,9);
        assert.equal(d.branches.flatMap(b=>b.routes).filter(Boolean).length,d.completed);
        assert.deepEqual(r.paths.jm[d.t+1].p,d.branches[win.i].q);
        assert.deepEqual(r.paths.jm[d.t+2].p,win.z);
        assert.deepEqual(r.paths.jm[d.t+2].v,win.memory);
      }
    }
  }
}
const r=S.simulate();
assert.deepEqual(r,S.simulate());
assert.equal(r.cfg.linked,false);
assert.equal(r.cfg.adam,.38);
assert.deepEqual(S.simulate({linked:true}).paths,S.simulate({linked:false,adam:.12}).paths);
for(const scene of Object.keys(S.scenes)){
  const example=S.simulate({scene});
  assert.equal(example.paths.ad[1].lr,S.tunedAdam[scene]);
  assert.equal(example.paths.ne[1].lr,.12);
}
const separate=S.simulate({linked:false,adam:.25});
assert.notDeepEqual(r.paths.ad,separate.paths.ad);
for(const id of ['jm','off','ne'])assert.deepEqual(r.paths[id],separate.paths[id]);
assert.equal(r.decisions[1].events[1].i,0);
assert.deepEqual([r.decisions[1].best.i,r.decisions[1].best.j],[1,1]);
assert.deepEqual(S.direction([0,0],[1,0]).d,[.81,0]);
const tie=S.search([0,0],[0,0],[0,0],()=>[0,0],()=>0,0,0,0);
assert.deepEqual(tie.best.key,[0,0,0,0]);
assert.equal(tie.completed,1);
console.log({trials,count,multiple});
