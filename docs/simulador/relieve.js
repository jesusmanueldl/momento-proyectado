/* Relieve de L(x,y). Malla ortográfica con búfer de profundidad, sin dependencias. */
'use strict';
const Relief=(()=>{
  const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
  const home=()=>({yaw:-.28,pitch:.84,zoom:1,x:0,y:0});
  const colors=[[9,46,82],[10,90,123],[12,146,152],[73,189,167],[169,216,153],[248,221,140],[241,165,98],[195,92,62]];
  const palette=Array.from({length:256},(_,n)=>{
    const u=n/255*6.999,k=Math.floor(u);
    return colors[k].map((x,j)=>x+(colors[k+1][j]-x)*(u-k));
  });

  function mesh(run,scene,linear){
    const pts=Object.values(run.paths).flatMap(a=>a.map(s=>s.p));
    // El dominio incluye todas las trayectorias y permanece fijo durante la reproducción.
    const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
    const x0=Math.min(-4.6,...xs)-.6,x1=Math.max(.75,...xs)+.65;
    const y0=Math.min(-1.15,...ys)-.65,y1=Math.max(2.1,...ys)+.5;
    const side=Math.max(x1-x0,y1-y0),cx=(x0+x1)/2,cy=(y0+y1)/2;
    const nx=Math.max(64,Math.round(144*(x1-x0)/side)),ny=Math.max(64,Math.round(144*(y1-y0)/side));
    const nodes=[];
    let peak=1e-9;
    for(let j=0;j<=ny;j++)for(let i=0;i<=nx;i++){
      const x=x0+(x1-x0)*i/nx,y=y0+(y1-y0)*j/ny,l=scene.f(x,y);
      peak=Math.max(peak,l);
      nodes.push({x:(x-cx)/side,y:(y-cy)/side,l});
    }
    const height=l=>linear?l/peak:Math.log1p(15*l/peak)/Math.log(16);
    const amp=.41;
    for(const p of nodes){
      p.z=height(p.l);p.zw=p.z*amp;
      const [dx,dy]=scene.grad(cx+side*p.x,cy+side*p.y);
      const slope=amp*side*(linear?1/peak:15/((peak+15*p.l)*Math.log(16)));
      const a=dx*slope,b=dy*slope;
      p.light=.77+.34*(.47*a+.39*b+.79)/Math.hypot(a,b,1);
    }
    return {nx,ny,nodes,peak,height,amp,local:(x,y)=>[(x-cx)/side,(y-cy)/side,height(scene.f(x,y))*amp]};
  }

  function frame(m,cam,w,h){
    const c=Math.cos(cam.yaw),s=Math.sin(cam.yaw),a=Math.cos(cam.pitch),b=Math.sin(cam.pitch);
    let left=Infinity,right=-Infinity,top=Infinity,bottom=-Infinity;
    for(const p of m.nodes){
      p.u=c*p.x+s*p.y;
      const far=c*p.y-s*p.x;
      p.v=-b*far-a*p.zw;p.depth=-a*far+b*p.zw;
      left=Math.min(left,p.u);right=Math.max(right,p.u);
      top=Math.min(top,p.v);bottom=Math.max(bottom,p.v);
    }
    const scale=cam.zoom*Math.min(w*.94/(right-left),h*.85/(bottom-top));
    const ox=w*(.5+cam.x)-scale*(right+left)/2,oy=h*(.50+cam.y)-scale*(bottom+top)/2;
    for(const p of m.nodes){p.u=ox+scale*p.u;p.v=oy+scale*p.v}
    function project(x,y,z){
      const far=c*y-s*x;
      return [ox+scale*(c*x+s*y),oy-scale*(b*far+a*z),-a*far+b*z];
    }
    return {scale,project,pos:(x,y)=>project(...m.local(x,y))};
  }

  // La cara más próxima determina el color de cada píxel, incluso al mirar de perfil.
  function raster(m,w,h,pixels){
    const depth=new Float32Array(w*h).fill(-Infinity);
    const heights=new Float32Array(w*h);
    function triangle(p,q,r){
      const ax=q.u-p.u,ay=q.v-p.v,bx=r.u-p.u,by=r.v-p.v,det=ax*by-ay*bx;
      if(Math.abs(det)<1e-9)return;
      const x0=Math.max(0,Math.ceil(Math.min(p.u,q.u,r.u))),x1=Math.min(w-1,Math.floor(Math.max(p.u,q.u,r.u)));
      const y0=Math.max(0,Math.ceil(Math.min(p.v,q.v,r.v))),y1=Math.min(h-1,Math.floor(Math.max(p.v,q.v,r.v)));
      const du=by/det,dv=-ay/det;
      for(let y=y0;y<=y1;y++){
        let u=(x0-p.u)*du-(y-p.v)*bx/det,v=(x0-p.u)*dv+(y-p.v)*ax/det;
        for(let x=x0;x<=x1;x++,u+=du,v+=dv){
          if(u< -1e-6||v< -1e-6||u+v>1.000001)continue;
          const k=y*w+x,d=p.depth+u*(q.depth-p.depth)+v*(r.depth-p.depth);
          if(d<=depth[k])continue;
          depth[k]=d;
          const z=p.z+u*(q.z-p.z)+v*(r.z-p.z);
          heights[k]=z;
          const tint=palette[clamp(Math.round(255*z),0,255)];
          const shade=det>0?.59:p.light+u*(q.light-p.light)+v*(r.light-p.light);
          pixels[4*k]=tint[0]*shade; pixels[4*k+1]=tint[1]*shade;
          pixels[4*k+2]=tint[2]*shade; pixels[4*k+3]=255;
        }
      }
    }
    const {nx,ny,nodes}=m;
    for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
      const k=j*(nx+1)+i;
      triangle(nodes[k],nodes[k+1],nodes[k+nx+2]);
      triangle(nodes[k],nodes[k+nx+2],nodes[k+nx+1]);
    }
    for(let k=w+1;k<depth.length;k++){
      if(depth[k]===-Infinity)continue;
      const z=heights[k],v=22*z,level=Math.round(v);
      const diff=Math.min(.48,22*(Math.abs(z-heights[k-1])+Math.abs(z-heights[k-w])));
      const ink=1-(level%4===0?.35:.21)*clamp(1.18-Math.abs(v-level)/Math.max(.002,diff),0,1);
      pixels[4*k]*=ink;pixels[4*k+1]*=ink;pixels[4*k+2]*=ink;
    }
    return depth;
  }
  return {home,mesh,frame,raster};
})();
if(typeof module!=='undefined')module.exports=Relief;
