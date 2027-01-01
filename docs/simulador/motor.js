/* JM-ProMo A*. Simulación 2D autónoma. La referencia es jm_astar/plan.py. */
'use strict';
const Sim = (() => {
  const N = 60, MU = 0.9, factors = [1, 0.5, 2], start = [-4.6, 2.1];
  const tunedAdam = {valle:0.38, elipse:0.36, ondas:0.48, cuenco:.2, canon:.5, cruces:.5};
  const defaults = {scene: 'valle', seed: 32, rate: 0.12, adam: tunedAdam.valle, linked: false, wd: 0.005, every: 20};
  const add = (a,b,s=1) => [a[0]+s*b[0],a[1]+s*b[1]];
  const mul = (a,s) => [a[0]*s,a[1]*s];
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1];
  const update = (p,d,lr,wd) => add(mul(p,1-lr*wd),d,-lr);
  const schedule = (t,rate) => rate*0.5*(1+Math.cos(Math.PI*t/N));
  const scenes = {
    cuenco:{
      name:'Cuenco circular',
      formula:'0.105(x² + y²)',
      f:(x,y)=>0.105*(x*x+y*y),
      grad:(x,y)=>[0.21*x,0.21*y]
    },
    canon:{
      name:'Cañón en U',
      formula:'0.045x² + 0.31(y − 1.6(1 − cos(0.68x)))²',
      f:(x,y)=>0.045*x*x+0.31*(y-1.6*(1-Math.cos(.68*x)))**2,
      grad:(x,y)=>{
        const dy=.62*(y-1.6*(1-Math.cos(.68*x)));
        return [.09*x-dy*1.6*.68*Math.sin(.68*x),dy];
      }
    },
    cruces:{
      name:'Valles cruzados',
      formula:'0.05(x² + y²) + 0.28(1 − cos(2x) cos(2y))',
      f:(x,y)=>.05*(x*x+y*y)+.28*(1-Math.cos(2*x)*Math.cos(2*y)),
      grad:(x,y)=>[.1*x+.56*Math.sin(2*x)*Math.cos(2*y),.1*y+.56*Math.cos(2*x)*Math.sin(2*y)]
    },
    valle: {
      name:'Valle sinuoso',
      formula:'0.045x² + 0.6(y − 0.7 sen(1.1x))²',
      f:(x,y) => 0.045*x*x+0.6*(y-0.7*Math.sin(1.1*x))**2,
      grad:(x,y) => {
        const q = y-0.7*Math.sin(1.1*x);
        return [0.09*x-1.2*q*0.77*Math.cos(1.1*x),1.2*q];
      }
    },
    elipse:{
      name:'Valle estrecho',
      formula:'0.025x² + 0.7(y + 0.3x)²',
      f:(x,y) => 0.025*x*x+0.7*(y+0.3*x)**2,
      grad:(x,y) => [0.05*x+0.42*(y+0.3*x),1.4*(y+0.3*x)]
    },
    ondas:{
      name:'Mínimos locales',
      formula:'0.038x² + 0.23y² + 0.27(1 − cos(2x))',
      f:(x,y) => 0.038*x*x+0.23*y*y+0.27*(1-Math.cos(2*x)),
      grad:(x,y) => [0.076*x+0.54*Math.sin(2*x),0.46*y]
    }
  };

  function random(seed) {
    let s = seed|0;
    return () => {
      s = (s+0x6D2B79F5)|0;
      let t = Math.imul(s^s>>>15,1|s);
      t = t+Math.imul(t^t>>>7,61|t)^t;
      return ((t^t>>>14)>>>0)/4294967296;
    };
  }

  function world(seed) {
    const r = random(seed*7919), noise = () => (r()+r()+r()-1.5)*0.3;
    return {
      batch: Array.from({length:N+2},()=>[noise(),noise()]),
      probe: Array.from({length:N+2},()=>[noise()*0.12,noise()*0.12])
    };
  }

  function direction(g,v,project=true) {
    const gg = dot(g,g), c = gg>0 && project ? Math.min(0,dot(v,g)/gg) : 0;
    const memory = add(mul(v,MU),g);
    const base = add(g,memory,MU);
    return {d:add(base,g,-MU*MU*c), memory, base, c};
  }

  // Orden completo también para la cota. En un empate de coste, L1 e índices importan.
  function compare(a,b) {
    for(let i=0;i<a.length;i++) if(a[i]!==b[i]) return a[i]-b[i];
    return 0;
  }
  function search(p,v,g,grad2,probe,lr1,lr2,wd) {
    const first = direction(g,v);
    const branches = factors.map((a,i) => {
      const q = update(p,first.d,a*lr1,wd), l1 = probe(q);
      return {i,q,l1,bound:[2*l1,l1,i,0],routes:[null,null,null]};
    });
    const order = branches.slice().sort((a,b)=>compare(a.bound,b.bound));
    const events = [{kind:'first'}];
    let best = null, expanded = 0, completed = 0;
    for (const b of order) {
      if (best && compare(b.bound,best.key)>=0) break;
      const second = direction(grad2(b.q),first.memory);
      expanded++;
      events.push({kind:'open',i:b.i});
      for (let j=0;j<3;j++) {
        if (best && compare([2*b.l1,b.l1,b.i,j],best.key)>=0) break;
        const z = update(b.q,second.d,lr2*factors[j],wd), l2 = probe(z);
        const key = [b.l1+Math.max(b.l1,l2),b.l1,b.i,j];
        const route = {i:b.i,j,key,z,l2,d:second.d,memory:second.memory};
        completed++;
        b.routes[j] = route;
        if (!best || compare(key,best.key)<0) best = route;
        events.push({kind:'route',i:b.i,j,best});
      }
    }
    events.push({kind:'prune',best},{kind:'apply',best});
    return {p,branches,first,best,events,expanded,completed,lr1,lr2};
  }

  // Una enumeración aparte, sin poda, para auditar la decisión sin alterar el entrenamiento.
  function exhaustive(p,v,g,grad2,probe,lr1,lr2,wd) {
    const a = direction(g,v), all = [];
    factors.forEach((m,i)=>{
      const q = update(p,a.d,m*lr1,wd), l1 = probe(q);
      const b = direction(grad2(q),a.memory);
      factors.forEach((n,j)=>{
        const z = update(q,b.d,n*lr2,wd), l2 = probe(z);
        all.push({i,j,l2,z,key:[l1+Math.max(l1,l2),l1,i,j],d:b.d,memory:b.memory});
      });
    });
    const best = all.slice().sort((x,y)=>compare(x.key,y.key))[0];
    return {all,best};
  }

  function simulate(options={}) {
    const cfg = {...defaults,adam:tunedAdam[options.scene ?? defaults.scene],...options};
    const {rate,seed,wd,every,linked,adam,scene} = cfg;
    const {f,grad} = scenes[scene], w = world(seed);
    const G = (p,t) => add(grad(...p),w.batch[t]);
    const paths = {}, decisions = [];
    for (const id of ['jm','off','ne','ad']) {
      let p = start, v = [0,0], s = [0,0], t = 0;
      const path = paths[id] = [{p,v,loss:f(...p),lr:0}];
      const save = (q,m,lr,d) => {
        p=q; v=m; t++;
        path.push({p,v,lr,d,loss:f(...p)});
      };
      while(t<N) {
        const g = G(p,t), lr = schedule(t,id==='ad'&&!linked ? adam : rate);
        if(id==='jm' && t%every===0 && t+1<N) {
          const args = [p,v,g,q=>G(q,t+1),q=>f(...add(q,w.probe[t])),lr,schedule(t+1,rate),wd];
          const d = search(...args);
          const check = exhaustive(...args);
          if(compare(d.best.key,check.best.key)!==0) throw Error('La poda cambió la decisión');
          decisions.push({...d,t,all:check.all});
          const {i,j,z,memory} = d.best;
          save(d.branches[i].q,d.first.memory,lr*factors[i],d.first.d);
          save(z,memory,d.lr2*factors[j],d.best.d);
        } else if(id==='ad') {
          const m = add(mul(v,0.9),g,0.1);
          s = s.map((x,k)=>0.999*x+0.001*g[k]**2);
          const d = m.map((x,k)=>(x/(1-0.9**(t+1)))/(Math.sqrt(s[k]/(1-0.999**(t+1)))+1e-8));
          save(update(p,d,lr,wd),m,lr,d);
        } else {
          const {d,memory} = direction(g,v,id!=='ne');
          save(update(p,d,lr,wd),memory,lr,d);
        }
      }
    }
    return {cfg,paths,decisions};
  }
  return {N,MU,start,defaults,tunedAdam,factors,scenes,schedule,world,direction,search,exhaustive,simulate};
})();
if (typeof module !== 'undefined') module.exports = Sim;
