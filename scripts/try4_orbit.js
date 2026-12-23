// Orthographic triangle rasterizer. A per-pixel depth buffer keeps thin dividers visible.
function mount(id,mesh,yaw,pitch,below){
  const el=$(id),ctx=el.getContext('2d')
  function draw(){
    const W=el.width=Math.round(el.clientWidth*2),H=el.height=Math.round(el.clientHeight*2)
    if(!W||!H)return
    const image=ctx.createImageData(W,H),z=new Float32Array(W*H).fill(-Infinity)
    const co=Math.cos(yaw),si=Math.sin(yaw),u=Math.cos(pitch),v=Math.sin(pitch)
    function project([x,y,h]){
      const d=si*x-co*y
      return [co*x+si*y,v*d-u*h,u*d+v*h]
    }
    const faces=mesh(yaw,pitch).map(([points,color])=>[points.map(project),color])
    const all=faces.flatMap(f=>f[0]),xs=all.map(p=>p[0]),ys=all.map(p=>p[1])
    const a=Math.min(...xs),b=Math.min(...ys),w=Math.max(...xs)-a,h=Math.max(...ys)-b
    const k=Math.min(.9*W/w,(H-94)/h),ox=(W-k*w)/2-a*k,oy=(H-k*h)/2-b*k+22
    function tri([x,y,d],[X,Y,D],[p,q,r],rgb){
      const A=X-x,B=Y-y,C=p-x,E=q-y,det=A*E-B*C
      if(Math.abs(det)<1e-7)return
      for(let j=Math.max(0,Math.floor(Math.min(y,Y,q)));j<=Math.min(H-1,Math.ceil(Math.max(y,Y,q)));j++){
        for(let i=Math.max(0,Math.floor(Math.min(x,X,p)));i<=Math.min(W-1,Math.ceil(Math.max(x,X,p)));i++){
          const m=((i-x)*E-(j-y)*C)/det,n=((j-y)*A-(i-x)*B)/det
          if(m<-.00001||n<-.00001||m+n>1.00001)continue
          const t=j*W+i,depth=d+m*(D-d)+n*(r-d)
          if(depth<z[t])continue
          z[t]=depth
          for(let l=0;l<3;l++)image.data[t*4+l]=rgb[l]*(1.035-.105*j/H)
          image.data[t*4+3]=255
        }
      }
    }
    for(const [points,rgb] of faces){
      const p=points.map(([x,y,d])=>[x*k+ox,y*k+oy,d])
      for(let i=2;i<p.length;i++)tri(p[0],p[i-1],p[i],rgb)
    }
    ctx.putImageData(image,0,0)
  }
  let last
  el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);last=e}
  el.onpointermove=e=>{
    if(!last)return
    yaw+=(e.clientX-last.clientX)*.009
    pitch=Math.max(below?-1.57:-1.2,Math.min(below?-.18:1.2,pitch+(e.clientY-last.clientY)*.009))
    last=e;draw()
  }
  el.onlostpointercapture=()=>last=null
  new ResizeObserver(draw).observe(el)
  draw()
  draw.pose=(a,p,underside=false)=>{yaw=a;pitch=p;below=underside;draw()}
  return draw
}
