// Semillas del ajuste separadas del ejemplo didáctico (32).
'use strict';
const S = require('./motor.js');
const rates = Array.from({length:25},(_,i)=>(i+1)*2/100);
const mean = xs => xs.reduce((a,b)=>a+b,0)/xs.length;

function score(scene,adam,start) {
  const loss=Array.from({length:50},(_,i)=>S.simulate({
    scene,seed:start+i,rate:.12,wd:.005,linked:false,adam
  }).paths.ad[S.N].loss);
  return mean(loss);
}
for (const scene of Object.keys(S.scenes)){
  const t=rates.map(adam=>({adam,loss:score(scene,adam,100)}));
  const best=t.reduce((a,b)=>a.loss<=b.loss?a:b);
  require('node:assert/strict').equal(S.tunedAdam[scene],best.adam);
  console.log(scene,best,'control 0.12',score(scene,.12,200),
    'control elegida',score(scene,best.adam,200));
}
