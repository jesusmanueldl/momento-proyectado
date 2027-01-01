'use strict';
const assert=require('node:assert/strict');
const S=require('../docs/simulador/motor.js');
const R=require('../docs/simulador/relieve.js');
let views=0;
for(const [scene,field] of Object.entries(S.scenes)){
  const run=S.simulate({scene}),copy=JSON.stringify(run);
  for(const linear of [false,true]){
    const mesh=R.mesh(run,field,linear);
    assert.equal(mesh.height(0),0);
    assert(Math.abs(mesh.height(mesh.peak)-1)<1e-12);
    for(const path of Object.values(run.paths))for(const step of path){
      const z=mesh.local(...step.p)[2]/mesh.amp;
      assert(Math.abs(mesh.height(step.loss)-z)<1e-12);
      if(linear)assert(Math.abs(z*mesh.peak-step.loss)<1e-9);
    }
    for(const [yaw,pitch] of [[-.28,.84],[0,.07],[2.3,1.3],[Math.PI,Math.PI/2]]){
      const w=280,h=192,rgba=new Uint8ClampedArray(w*h*4);
      const view=R.frame(mesh,{...R.home(),yaw,pitch},w,h);
      const depth=R.raster(mesh,w,h,rgba);
      assert(depth.some(Number.isFinite));
      for(let i=0;i<depth.length;i++)assert.equal(rgba[i*4+3],Number.isFinite(depth[i])?255:0);
      for(const path of Object.values(run.paths))for(const step of path){
        const [x,y,z]=view.pos(...step.p);
        assert(x>=0&&x<w&&y>=0&&y<h&&Number.isFinite(z));
      }
      views++;
    }
  }
  assert.equal(JSON.stringify(run),copy);
  for(const {t,best,lr1,lr2} of run.decisions){
    assert.equal(run.paths.jm[t+1].lr,lr1*S.factors[best.i]);
    assert.equal(run.paths.jm[t+2].lr,lr2*S.factors[best.j]);
  }
}
console.log(views+' vistas verificadas sin alterar las trayectorias.');
