#!/usr/bin/env python3
"""Write a small browser point-cloud viewer for the existing-room visual twin."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Write visual twin viewer")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads((args.output / "visual_twin_points.json").read_text())
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Try 3 — Existing Room Visual Twin</title><style>html,body{{margin:0;height:100%;overflow:hidden;background:#081018;color:#eef4f8;font:14px system-ui}}#panel{{position:fixed;z-index:2;left:14px;top:14px;background:#111923f2;padding:14px 16px;border-radius:10px;width:360px}}#panel h2{{margin:0 0 6px;font-size:18px}}#panel p{{color:#b9c8d5;line-height:1.35}}button{{padding:6px 10px;margin-right:6px;background:#243242;color:#fff;border:1px solid #596b7d;border-radius:6px}}#view{{display:block;width:100%;height:100%}}</style></head><body><div id="panel"><h2>Try 3 · Existing-room visual twin</h2><p>Source-colored point evidence from the aligned photos. This is appearance evidence only; it is not the editable room model.</p><button id="reset">Reset view</button><p id="status"></p></div><canvas id="view"></canvas><script>const data={json.dumps(payload,separators=(',',':'))};const canvas=document.querySelector('#view'),gl=canvas.getContext('webgl',{{antialias:true,alpha:false}});const vs=`attribute vec3 p;attribute vec3 c;uniform mat4 m;varying vec3 col;void main(){{col=c;gl_Position=m*vec4(p,1.);gl_PointSize=2.2;}}`;const fs=`precision mediump float;varying vec3 col;void main(){{gl_FragColor=vec4(col,1.);}}`;function sh(t,s){{let x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);return x;}}let pr=gl.createProgram();gl.attachShader(pr,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pr);gl.useProgram(pr);let pb=gl.createBuffer(),cb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data.points.flat()),gl.STATIC_DRAW);let pl=gl.getAttribLocation(pr,'p');gl.enableVertexAttribArray(pl);gl.vertexAttribPointer(pl,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ARRAY_BUFFER,cb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data.colors_rgb.flat().map(v=>v/255)),gl.STATIC_DRAW);let cl=gl.getAttribLocation(pr,'c');gl.enableVertexAttribArray(cl);gl.vertexAttribPointer(cl,3,gl.FLOAT,false,0,0);let ml=gl.getUniformLocation(pr,'m');function mul(a,b){{let r=Array(16).fill(0);for(let i=0;i<4;i++)for(let j=0;j<4;j++)for(let k=0;k<4;k++)r[i*4+j]+=a[i*4+k]*b[k*4+j];return r;}}function look(eye,target){{let z=norm(sub(eye,target)),x=norm(cross([0,0,1],z)),y=cross(z,x);return[x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,eye),-dot(y,eye),-dot(z,eye),1];}}function sub(a,b){{return[a[0]-b[0],a[1]-b[1],a[2]-b[2]];}}function dot(a,b){{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}}function cross(a,b){{return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}}function norm(a){{let l=Math.hypot(...a)||1;return a.map(v=>v/l);}}let cam={{eye:[0,7,3],target:[0,2.5,1.1]}};function render(){{canvas.width=innerWidth;canvas.height=innerHeight;gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(.03,.05,.07,1);gl.clear(gl.COLOR_BUFFER_BIT);let a=canvas.width/canvas.height,f=1/Math.tan(58*Math.PI/360),nf=1/(.05-100),p=[f/a,0,0,0,0,f,0,0,0,0,(100+.05)*nf,-1,0,0,2*100*.05*nf,0];gl.uniformMatrix4fv(ml,false,new Float32Array(mul(p,look(cam.eye,cam.target))));gl.drawArrays(gl.POINTS,0,data.points.length);}}document.querySelector('#status').textContent=`${{data.point_count}} source-colored points · visual evidence only`;document.querySelector('#reset').onclick=()=>{{cam={{eye:[0,7,3],target:[0,2.5,1.1]}};render();}};canvas.onpointerdown=e=>canvas._d={{x:e.clientX,y:e.clientY}};canvas.onpointermove=e=>{{if(!canvas._d)return;let dx=e.clientX-canvas._d.x,dy=e.clientY-canvas._d.y;cam.eye[0]+=dx*.01;cam.eye[2]-=dy*.01;canvas._d={{x:e.clientX,y:e.clientY}};render();}};canvas.onpointerup=()=>canvas._d=null;addEventListener('resize',render);render();</script></body></html>'''
    (args.output / "visual_twin.html").write_text(html)
    print(args.output / "visual_twin.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
