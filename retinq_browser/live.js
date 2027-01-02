const assetRoot='/device/';
let engine;
function canvas(w,h){
 const c=document.createElement('canvas'); c.width=w;c.height=h;return c;
}
// Approximate the two contour boxes with the largest connected foreground region.
function region(gray,w,h,t){
 const mask=gray.map(x=>x>t?1:0),queue=new Int32Array(mask.length);
 let largest=0,box;
 for(let p=0;p<mask.length;p++){
  if(!mask[p])continue;
  let lo=w,hi=-1,top=h,last=-1,end=1;queue[0]=p;mask[p]=0;
  for(let j=0;j<end;j++){
   let q=queue[j],x=q%w,y=(q/w)|0;
   lo=Math.min(lo,x);hi=Math.max(hi,x);top=Math.min(top,y);last=Math.max(last,y);
   for(let r=Math.max(0,y-1);r<=Math.min(h-1,y+1);r++)
    for(let k=r*w+Math.max(0,x-1);k<=r*w+Math.min(w-1,x+1);k++)
     if(mask[k]){mask[k]=0;queue[end++]=k}
  }
  if(end>largest){largest=end;box=[Math.max(0,lo-10),Math.max(0,top-10),Math.min(w,hi+11),Math.min(h,last+11)]}
 }
 return box;
}
function bounds(gray,w,h){
 const a=region(gray,w,h,5),b=region(gray,w,h,10),full=[0,0,w,h];
 if(!a||!b)return full;
 const area=v=>(v[2]-v[0])*(v[3]-v[1]),overlap=i=>Math.max(0,Math.min(a[i+2],b[i+2])-Math.max(a[i],b[i]));
 return Math.min(area(a),area(b))<.7*w*h||area(a)+area(b)-2*overlap(0)*overlap(1)>.05*w*h?full:a;
}
async function preprocess(file){
 const bitmap=await createImageBitmap(file,{colorSpaceConversion:'none'});
 try{
  const w=bitmap.width,h=bitmap.height;
  if(Math.min(w,h)<32||w*h>24000000)throw Error('Use images of 32 px per side or larger, up to 24 megapixels.');
  const src=canvas(w,h),ctx=src.getContext('2d');ctx.drawImage(bitmap,0,0);
  const pixels=ctx.getImageData(0,0,w,h).data,gray=new Uint8Array(w*h);
  let min=255,max=0;
  for(let i=0;i<gray.length;i++){
   let n=4*i,v=(4899*pixels[n]+9617*pixels[n+1]+1868*pixels[n+2]+8192)>>14;
   gray[i]=v;min=Math.min(min,v);max=Math.max(max,v)
  }
  if(min===max)throw Error('Blank image. Select a retinal photograph.');
  const [x,y,right,bottom]=bounds(gray,w,h),cw=right-x,ch=bottom-y,scale=384/Math.max(cw,ch);
  const W=Math.max(1,Math.round(cw*scale)),H=Math.max(1,Math.round(ch*scale));
  const out=canvas(384,384),g=out.getContext('2d');
  g.fillStyle='black';g.fillRect(0,0,384,384);
  // Area resampling into the centered 384 square.
  const frame=g.getImageData(0,0,384,384),d=frame.data;
  for(let j=0;j<H;j++)for(let i=0;i<W;i++){
   const x0=x+i*cw/W,x1=x+(i+1)*cw/W,y0=y+j*ch/H,y1=y+(j+1)*ch/H;
   let r=0,gc=0,b=0;
   for(let row=Math.floor(y0);row<y1;row++)for(let col=Math.floor(x0);col<x1;col++){
    const f=(Math.min(row+1,y1)-Math.max(row,y0))*(Math.min(col+1,x1)-Math.max(col,x0)),k=4*(row*w+col);
    r+=pixels[k]*f;gc+=pixels[k+1]*f;b+=pixels[k+2]*f;
   }
   const k=4*((j+((384-H)>>1))*384+i+((384-W)>>1)),s=W*H/(cw*ch);
   d[k]=r*s;d[k+1]=gc*s;d[k+2]=b*s
  }
  g.putImageData(frame,0,0);src.width=1;
  return out;
 }finally{bitmap.close()}
}
function rgb(c){
 const p=c.getContext('2d').getImageData(0,0,384,384).data,a=new Float32Array(384*384*3);
 for(let i=0,j=0;i<p.length;i+=4){a[j++]=p[i];a[j++]=p[i+1];a[j++]=p[i+2]}
 return a;
}
async function infer(data){
 if(!engine){
  ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=location.origin+assetRoot;
  const response=await fetch(assetRoot+'g.onnx',{cache:'force-cache'});
  if(!response.ok)throw Error('Model download failed. Check your connection and retry.');
  const buffer=await response.arrayBuffer();
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buffer)),x=>x.toString(16).padStart(2,'0')).join('');
  if(hash!==modelHash)throw Error('Model version mismatch. Refresh the page.');
  engine=await ort.InferenceSession.create(new Uint8Array(buffer),{executionProviders:['wasm']});
 }
 const {scores,maps}=await engine.run({pixels:new ort.Tensor('float32',data,[1,384,384,3])});
 if(scores.data.length!==5||maps.data.length!==720||!scores.data.every(Number.isFinite)||!maps.data.every(Number.isFinite))throw Error('Invalid model output.');
 const grade=scores.data.indexOf(Math.max(...scores.data));
 return {grade,scores:Array.from(scores.data),map:Array.from(maps.data.slice(grade*144,(grade+1)*144))};
}
function activation(c,map){
 const max=Math.max(...map);if(max<=0)return null;
 const small=canvas(12,12),s=small.getContext('2d'),f=s.createImageData(12,12);
 map.forEach((v,i)=>{f.data[i*4]=255*v/max;f.data[i*4+3]=255});s.putImageData(f,0,0);
 const heat=canvas(384,384),g=heat.getContext('2d');g.drawImage(small,0,0,384,384);
 const h=g.getImageData(0,0,384,384).data,frame=c.getContext('2d').getImageData(0,0,384,384),p=frame.data;
 for(let k=0;k<p.length;k+=4){
  const t=h[k]/255,a=.72*t;
  p[k]=p[k]*(1-a)+255*a;p[k+1]=p[k+1]*(1-a)+255*t*t*a;p[k+2]=p[k+2]*(1-a)+30.6*a;
 }
 g.putImageData(frame,0,0);return heat.toDataURL();
}
async function devicePair(){
 const say=t=>document.querySelector('#busy span').textContent=t;
 say('Preparing both views on this device…');
 const a=await preprocess(files[0]),b=await preprocess(files[1]),u=rgb(a),v=rgb(b);
 if(u.every((x,i)=>x===v[i]))throw Error('Select two different views of the same eye.');
 say(engine?'Running view 1 of 2…':'Loading the model and runtime (about 60 MB on first use)…');
 const one=await infer(u);say('Running view 2 of 2…');const two=await infer(v);
 return {grades:[one.grade,two.grade],ref:null,pdf:reports[5*one.grade+two.grade],
 images:[[a.toDataURL(),activation(a,one.map)],[b.toDataURL(),activation(b,two.map)]]};
}
