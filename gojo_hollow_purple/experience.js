import {createArena,cast,stepArena,aimDirection,TECHNIQUES} from './combat.mjs';

const MERGE_DIST=0.13, CHARGE_TIME=0.8, BEAM_DUR=2.5, COOLDOWN_DUR=1.0, CINEMATIC_BAR_MAX=0.13, TWO_PI=Math.PI*2;
const State={IDLE:0,BLUE:1,RED:2,BOTH:3,MERGING:4,CHARGING:5,HOLDING:6,SHOOTING:7,COOLDOWN:8};
const STATE_NAMES=Object.keys(State).map(k=>k.toLowerCase());
const PHASE_LABELS=[
  ['NEUTRAL / 無限','Infinity awaits.','Show your left hand for Blue or your right hand for Red.'],
  ['LAPSE / 蒼','Attraction.','Blue is summoned by your left hand.'],
  ['REVERSAL / 赫','Repulsion.','Red is summoned by your right hand.'],
  ['LIMITLESS / 無下限','Two infinities.','Touch both hands’ fingertips to converge them.'],
  ['CONVERGENCE / 虚式','The collision.','Keep your fingertips together.'],
  ['HOLLOW TECHNIQUE / 茈','Beyond infinity.','Hold steady. Purple is forming at your fingertips.'],
  ['HOLLOW TECHNIQUE / 茈','Take aim.','Purple is on your right hand. Cross its fingertips, then uncross to release.'],
  ['HOLLOW TECHNIQUE / 茈','Hollow Purple.','A destructive path through the training field.'],
  ['RECOVERY / 無限','After the silence.','Let the energy settle.'],
];
const PAL={
  blue:['rgb(30,100,255)','rgb(0,180,255)','rgb(80,160,255)','rgb(150,200,255)'],
  red:['rgb(255,40,40)','rgb(255,80,20)','rgb(255,120,60)','rgb(255,200,150)'],
  purple:['rgb(120,0,200)','rgb(180,50,255)','rgb(80,0,160)','rgb(200,100,255)','rgb(255,255,255)'],
  hold:['rgb(120,0,200)','rgb(180,50,255)','rgb(60,0,120)','rgb(200,100,255)'],
  trail:['rgb(100,0,180)','rgb(60,0,120)','rgb(180,80,255)','rgb(40,0,80)'],
  impact:['rgb(120,0,200)','rgb(180,50,255)','rgb(60,0,120)','rgb(255,200,255)','rgb(255,255,255)','rgb(0,0,0)'],
};
const PALM_IDS=[0,5,9,13,17], TIP_IDS=[4,8,12,16,20];
const isBlueState=s=>s===State.BLUE||(s>=State.BOTH&&s<=State.CHARGING);
const isRedState=s=>s>=State.RED&&s<=State.CHARGING;

let state=State.IDLE, mode=null, running=false, raf=0, attempt=0;
let reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
let arena=createArena();
let lastTrackingAt=0, lastDetectionAt=0, lastVideoTime=-1, lostSince=0;
let pulse=0, chargeProgress=0, mergeStart=0, shootStart=0, cooldownStart=0;
let flashIntensity=0, shakeIntensity=0, chromaticIntensity=0, releaseBurst=0;
let mergeCenter={x:.5,y:.5}, holdingHand=null, holdPurplePos={x:.5,y:.5}, aimAngle=0, holdArmed=false;
let purpleSpherePos=null, shootOrigin={x:.5,y:.5};
let leftPalm=null, rightPalm=null, leftTips=[], rightTips=[];
let leftSign=false, rightSign=false, leftSize=0, rightSize=0, rightFingerDir=null;
let leftCrossFrames=0, rightCrossFrames=0, leftReleaseFrames=0, rightReleaseFrames=0;
let particles=[], emissionClock=0, lastTime=performance.now()/1000;
const particlePool=[];

// Pre-allocated scratch buffers for zero-allocation hand landmark processing.
const mkPts=n=>Array.from({length:n},()=>({x:0,y:0}));
const lmScratch=[mkPts(21),mkPts(21)];
const handBuf={
  Left:{palm:{x:0,y:0},tips:mkPts(5),dir:{x:0,y:-1}},
  Right:{palm:{x:0,y:0},tips:mkPts(5),dir:{x:0,y:-1}},
};

const $=id=>document.getElementById(id);
const video=$('cam'), distC=$('distortion'), fxC=$('fx'), hudC=$('hud');
const dist=distC.getContext('2d'), fx=fxC.getContext('2d'), hud=hudC.getContext('2d');
function resize(){const w=window.innerWidth,h=window.innerHeight;distC.width=fxC.width=hudC.width=w;distC.height=fxC.height=hudC.height=h;}
window.addEventListener('resize',resize); resize();

let handLandmarker=null;
async function initMediaPipe(){
  const {HandLandmarker,FilesetResolver}=await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs');
  const vision=await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm');
  const options={baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',delegate:'GPU'},runningMode:'VIDEO',numHands:2,minHandDetectionConfidence:.6,minHandPresenceConfidence:.6,minTrackingConfidence:.5};
  try{return await HandLandmarker.createFromOptions(vision,options);}
  catch{options.baseOptions.delegate='CPU';return await HandLandmarker.createFromOptions(vision,options);}
}
function stopCamera(){
  video.srcObject?.getTracks().forEach(t=>t.stop());
  video.srcObject=null;
  handLandmarker?.close(); handLandmarker=null;
}
// Match mirrored object-fit:cover video, including portrait/landscape crop.
function screenLandmark(p){
  const W=innerWidth||1,H=innerHeight||1,vw=video.videoWidth||1280,vh=video.videoHeight||720;
  const scale=Math.max(W/vw,H/vh);
  return {...p,x:1-(p.x*vw*scale-(vw*scale-W)/2)/W,y:(p.y*vh*scale-(vh*scale-H)/2)/H};
}

function twoFingersUp(lm){
  // Squared wrist-relative distances work with rotated hands and avoid 8 hypot calls.
  const W=innerWidth||1,H=innerHeight||1,W2=W*W,H2=H*H,wx=lm[0].x,wy=lm[0].y;
  const ext=(tip,pip)=>{
    const tx=lm[tip].x-wx,ty=lm[tip].y-wy,px=lm[pip].x-wx,py=lm[pip].y-wy;
    return (tx*tx*W2+ty*ty*H2)>(px*px*W2+py*py*H2)*1.2544;
  };
  return ext(8,6)&&ext(12,10)&&!ext(16,14)&&!ext(20,18);
}
function crossingSign(lm){
  const W=innerWidth||1,H=innerHeight||1;
  return (lm[5].x-lm[9].x)*(lm[8].x-lm[12].x)*W*W+(lm[5].y-lm[9].y)*(lm[8].y-lm[12].y)*H*H;
}

function processHands(result){
  leftPalm=rightPalm=null; leftTips=[]; rightTips=[];
  leftSign=rightSign=false; rightFingerDir=null;
  let leftCrossed=false, rightCrossed=false, leftReleased=false, rightReleased=false;
  const lms=result.landmarks;
  if(!lms?.length){leftCrossFrames=rightCrossFrames=leftReleaseFrames=rightReleaseFrames=0;return;}

  const W=innerWidth||1,H=innerHeight||1,vw=video.videoWidth||1280,vh=video.videoHeight||720;
  const scale=Math.max(W/vw,H/vh), sx=vw*scale/W, sy=vh*scale/H, ox=1+(vw*scale-W)/(2*W), oy=-(vh*scale-H)/(2*H);

  for(let h=0;h<lms.length&&h<2;h++){
    const raw=lms[h], lm=lmScratch[h];
    for(let i=0;i<21;i++){lm[i].x=ox-raw[i].x*sx;lm[i].y=oy+raw[i].y*sy;}
    const isRight=result.handedness[h][0].categoryName==='Right';
    const buf=isRight?handBuf.Right:handBuf.Left;
    let px=0,py=0;
    for(let i=0;i<5;i++){const p=lm[PALM_IDS[i]];px+=p.x;py+=p.y;}
    buf.palm.x=px*0.2; buf.palm.y=py*0.2;
    for(let i=0;i<5;i++){const t=lm[TIP_IDS[i]];buf.tips[i].x=t.x;buf.tips[i].y=t.y;}
    const sign=twoFingersUp(lm), cs=sign?crossingSign(lm):0;
    const crossed=sign&&cs<0, released=sign&&cs>=0;
    const d0x=lm[0].x-lm[9].x, d0y=lm[0].y-lm[9].y, size=Math.sqrt(d0x*d0x+d0y*d0y);

    // Use tracker label directly: screenLandmark mirrors coordinates, not physical handedness.
    if(isRight){
      const fx=(lm[8].x+lm[12].x)*0.5-lm[0].x, fy=(lm[8].y+lm[12].y)*0.5-lm[0].y;
      const len=Math.sqrt(fx*fx+fy*fy)||0.001;
      buf.dir.x=fx/len; buf.dir.y=fy/len;
      rightPalm=buf.palm; rightTips=buf.tips; rightSign=sign; rightSize=size;
      rightCrossed=crossed; rightReleased=released; rightFingerDir=buf.dir;
    }else{
      leftPalm=buf.palm; leftTips=buf.tips; leftSign=sign; leftSize=size;
      leftCrossed=crossed; leftReleased=released;
    }
  }
  leftCrossFrames=leftCrossed?Math.min(6,leftCrossFrames+1):Math.max(0,leftCrossFrames-1);
  rightCrossFrames=rightCrossed?Math.min(6,rightCrossFrames+1):Math.max(0,rightCrossFrames-1);
  leftReleaseFrames=leftReleased?Math.min(6,leftReleaseFrames+1):Math.max(0,leftReleaseFrames-1);
  rightReleaseFrames=rightReleased?Math.min(6,rightReleaseFrames+1):Math.max(0,rightReleaseFrames-1);
}

// Pooled particle system with zero-allocation ring-buffer trails.
function spawn(x,y,vx,vy,life,r,g,b,size,type='normal'){
  if(particles.length>=(reduced?250:1400))return;
  const p=particlePool.length?particlePool.pop():{x:0,y:0,vx:0,vy:0,life:0,maxLife:1,size:1,color:'',drag:1,tx:new Float32Array(8),ty:new Float32Array(8),tHead:0,tLen:0};
  p.x=x;p.y=y;p.vx=vx;p.vy=vy;p.life=life;p.maxLife=life>0?life:1e-4;p.size=size;
  p.color=typeof r==='string'?r:`rgb(${r},${g},${b})`;
  p.drag=type==='blue'?0.96:(type==='trail'||type==='hold')?0.95:1;
  p.tHead=0;p.tLen=0;
  particles.push(p);
}
const pick=arr=>arr[(Math.random()*arr.length)|0];
function emitVortex(cx,cy,n,pal,dMin,dSpan,spMin,spSpan,lMin,lSpan,sMin,sSpan,type,swirl){
  for(let i=0;i<n;i++){
    const a=Math.random()*TWO_PI, d=dMin+Math.random()*dSpan, sp=spMin+Math.random()*spSpan;
    const inA=a+Math.PI+(swirl?0.8*(Math.random()>0.5?1:-1):(Math.random()-0.5)*0.5);
    spawn(cx+Math.cos(a)*d,cy+Math.sin(a)*d,Math.cos(inA)*sp,Math.sin(inA)*sp,lMin+Math.random()*lSpan,pick(pal),0,0,sMin+Math.random()*sSpan,type);
  }
}
function emitRadial(cx,cy,n,pal,dMin,dSpan,spMin,spSpan,lMin,lSpan,sMin,sSpan,type,driftX=0,driftY=0){
  for(let i=0;i<n;i++){
    const a=Math.random()*TWO_PI, d=dSpan?dMin+Math.random()*dSpan:0, sp=spMin+Math.random()*spSpan;
    const ca=Math.cos(a), sa=Math.sin(a);
    spawn(cx+ca*d,cy+sa*d,ca*sp+driftX,sa*sp+driftY,lMin+Math.random()*lSpan,pick(pal),0,0,sMin+Math.random()*sSpan,type);
  }
}
const emitImpactBurst=(cx,cy,n=200)=>emitRadial(cx,cy,n,PAL.impact,0,0,0.05,0.5,0.5,1.5,2,8,'impact');

function updateParticles(dt){
  let i=0;
  while(i<particles.length){
    const p=particles[i];
    p.tx[p.tHead]=p.x; p.ty[p.tHead]=p.y;
    p.tHead=(p.tHead+1)&7;
    if(p.tLen<8)p.tLen++;
    p.x+=p.vx*dt; p.y+=p.vy*dt;
    if(p.drag!==1){p.vx*=p.drag;p.vy*=p.drag;}
    p.life-=dt;
    if(p.life<=0){
      const last=particles.pop();
      if(i<particles.length)particles[i]=last;
      particlePool.push(p);
    }else i++;
  }
}

function drawParticles(ctx,W,H){
  for(let i=0;i<particles.length;i++){
    const p=particles[i], px=p.x*W, py=p.y*H;
    if(px<-80||px>W+80||py<-80||py>H+80)continue;
    const alpha=p.life>0?p.life/p.maxLife:0, r=p.size*alpha, len=p.tLen;
    ctx.fillStyle=p.color;
    if(len){
      const invLen=1/len, start=(p.tHead-len)&7;
      for(let k=0;k<len;k++){
        const idx=(start+k)&7, frac=k*invLen, tr=r*frac*0.6;
        ctx.globalAlpha=frac*0.3*alpha;
        ctx.beginPath();
        ctx.arc(p.tx[idx]*W,p.ty[idx]*H,tr>0.5?tr:0.5,0,TWO_PI);
        ctx.fill();
      }
    }
    ctx.globalAlpha=alpha*0.9;
    ctx.beginPath();ctx.arc(px,py,r,0,TWO_PI);ctx.fill();
  }
  ctx.globalAlpha=1;
}

// Procedural visual effects
function strokeArc(ctx,x,y,r,a0,a1,alpha,color,lw){
  ctx.globalAlpha=alpha;ctx.strokeStyle=color;ctx.lineWidth=lw;
  ctx.beginPath();ctx.arc(x,y,r,a0,a1);ctx.stroke();
}
function fillGradCircle(ctx,cx,cy,r0,r1,stops,alpha){
  const g=ctx.createRadialGradient(cx,cy,r0,cx,cy,r1);
  for(let i=0;i<stops.length;i+=2)g.addColorStop(stops[i],stops[i+1]);
  ctx.globalAlpha=alpha;ctx.fillStyle=g;ctx.beginPath();ctx.arc(cx,cy,r1,0,TWO_PI);ctx.fill();
}
const BLUE_STOPS=[0,'rgba(0,0,20,0.9)',0.4,'rgba(0,20,80,0.7)',0.7,'rgba(0,80,200,0.4)',0.9,'rgba(0,150,255,0.15)',1,'rgba(0,150,255,0)'];
const RED_STOPS=[0,'rgba(255,255,240,0.95)',0.2,'rgba(255,200,150,0.8)',0.5,'rgba(255,60,30,0.6)',0.8,'rgba(200,20,0,0.25)',1,'rgba(150,0,0,0)'];
const PURPLE_STOPS=[0,'rgba(0,0,0,0.97)',0.3,'rgba(20,0,40,0.9)',0.5,'rgba(60,0,120,0.7)',0.7,'rgba(120,30,200,0.4)',0.85,'rgba(160,60,255,0.15)',1,'rgba(180,80,255,0)'];
const HAZE_STOPS=[0,'rgba(140,40,255,0.2)',0.5,'rgba(100,20,200,0.08)',1,'rgba(80,0,160,0)'];

function drawBlueOrb(ctx,W,H,nx,ny,size,p){
  const cx=nx*W,cy=ny*H,r=size*W*0.32*(1+0.08*Math.sin(p*5));
  for(let i=4;i>0;i--)strokeArc(ctx,cx,cy,r+i*18+6*Math.sin(p*4+i),0,TWO_PI,0.06*(1-i/5),'rgb(0,140,255)',1.5);
  fillGradCircle(ctx,cx,cy,0,r,BLUE_STOPS,1);
  strokeArc(ctx,cx,cy,r*0.85,0,TWO_PI,0.7,'rgba(50,150,255,0.8)',2);
  for(let i=0;i<3;i++){const a=p*3+i*TWO_PI/3;strokeArc(ctx,cx,cy,r+8,a,a+1.2,0.5,'rgba(80,180,255,0.7)',1.5);}
  ctx.globalAlpha=0.6;ctx.fillStyle='rgba(180,220,255,0.8)';
  ctx.beginPath();ctx.arc(cx,cy,2+1.5*Math.sin(p*12),0,TWO_PI);ctx.fill();
  ctx.globalAlpha=1;
}
function drawRedOrb(ctx,W,H,nx,ny,size,p){
  const cx=nx*W,cy=ny*H,r=size*W*0.3*(1+0.12*Math.sin(p*7));
  for(let i=0;i<3;i++){const ph=(p*2+i*0.7)%2;strokeArc(ctx,cx,cy,r+ph*40,0,TWO_PI,Math.max(0,0.4*(1-ph/2)),'rgba(255,60,30,0.8)',2-ph*0.8);}
  fillGradCircle(ctx,cx,cy,0,r,RED_STOPS,1);
  strokeArc(ctx,cx,cy,r*0.7,0,TWO_PI,0.6,'rgba(255,100,50,0.9)',2);
  ctx.globalAlpha=0.4;ctx.strokeStyle='rgba(255,200,100,0.6)';ctx.lineWidth=1;
  for(let i=0;i<8;i++){
    const a=p*2+i*TWO_PI/8,ca=Math.cos(a),sa=Math.sin(a),inner=r*0.8,outer=r+10+8*Math.sin(p*10+i*2);
    ctx.beginPath();ctx.moveTo(cx+ca*inner,cy+sa*inner);ctx.lineTo(cx+ca*outer,cy+sa*outer);ctx.stroke();
  }
  ctx.globalAlpha=1;
}
function drawPurpleVoid(ctx,W,H,nx,ny,r,p,intensity=1){
  const cx=nx*W,cy=ny*H;
  for(let i=6;i>0;i--)strokeArc(ctx,cx,cy,r+i*20+8*Math.sin(p*3+i*0.5),0,TWO_PI,0.04*(1-i/7)*intensity,'rgba(150,50,255,0.6)',1);
  fillGradCircle(ctx,cx,cy,0,r,PURPLE_STOPS,intensity);
  strokeArc(ctx,cx,cy,r*0.75,0,TWO_PI,0.8*intensity,'rgba(180,60,255,0.9)',2.5);
  fillGradCircle(ctx,cx,cy,r*0.8,r*2,HAZE_STOPS,intensity);
  for(let i=0;i<4;i++){const a=p*4+i*TWO_PI/4;strokeArc(ctx,cx,cy,r+5,a,a+0.8,0.6*intensity,'rgba(200,120,255,0.7)',1.5);}
  for(let i=0;i<3;i++){const a=-p*6+i*TWO_PI/3;strokeArc(ctx,cx,cy,r*0.5,a,a+0.6,0.4*intensity,'rgba(255,200,255,0.5)',1);}
  ctx.fillStyle='rgba(200,150,255,0.8)';
  for(let i=0;i<5;i++){
    const fa=p*8+i*1.3,fd=r*0.4*Math.abs(Math.sin(fa));
    ctx.globalAlpha=0.3*Math.abs(Math.sin(fa*2))*intensity;
    ctx.beginPath();ctx.arc(cx+Math.cos(fa)*fd,cy+Math.sin(fa)*fd,1.5,0,TWO_PI);ctx.fill();
  }
  ctx.globalAlpha=1;
}
function drawFingerThreads(ctx,W,H,palm,tips,color,p){
  const px=palm.x*W,py=palm.y*H;
  ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=1.2;
  for(let i=0;i<tips.length;i++){
    const tx=tips[i].x*W,ty=tips[i].y*H;
    ctx.globalAlpha=0.35;
    ctx.beginPath();ctx.moveTo(tx,ty);ctx.quadraticCurveTo((px+tx)*0.5+10*Math.sin(p*5+i*1.3),(py+ty)*0.5+10*Math.cos(p*4+i*1.1),px,py);ctx.stroke();
    ctx.globalAlpha=0.7;
    ctx.beginPath();ctx.arc(tx,ty,2+2*Math.sin(p*7+i),0,TWO_PI);ctx.fill();
  }
  ctx.globalAlpha=1;
}
function drawAimLine(ctx,W,H,fromX,fromY,angle,p){
  const cx=fromX*W,cy=fromY*H,len=60+10*Math.sin(p*6),ex=cx+Math.cos(angle)*len,ey=cy+Math.sin(angle)*len;
  ctx.globalAlpha=0.3;ctx.strokeStyle='rgba(180,80,255,0.6)';ctx.lineWidth=1.5;ctx.setLineDash([6,6]);
  ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(ex,ey);ctx.stroke();ctx.setLineDash([]);
  ctx.beginPath();ctx.moveTo(ex,ey);ctx.lineTo(ex-Math.cos(angle-0.4)*8,ey-Math.sin(angle-0.4)*8);
  ctx.moveTo(ex,ey);ctx.lineTo(ex-Math.cos(angle+0.4)*8,ey-Math.sin(angle+0.4)*8);ctx.stroke();
  ctx.globalAlpha=1;
}
function drawTravelingSphere(ctx,W,H,nx,ny,radius,p,age,angle){
  drawPurpleVoid(ctx,W,H,nx,ny,radius,p,Math.min(1,age*3));
  const cx=nx*W,cy=ny*H,trailLen=radius*6,ca=Math.cos(angle),sa=Math.sin(angle);
  const g=ctx.createLinearGradient(cx-ca*trailLen,cy-sa*trailLen,cx,cy);
  g.addColorStop(0,'rgba(0,0,0,0)');g.addColorStop(0.4,'rgba(40,0,80,0.15)');g.addColorStop(0.8,'rgba(20,0,40,0.3)');g.addColorStop(1,'rgba(0,0,0,0.1)');
  ctx.globalAlpha=0.6;ctx.fillStyle=g;
  ctx.save();ctx.translate(cx,cy);ctx.rotate(angle+Math.PI);ctx.fillRect(0,-radius*1.5,trailLen,radius*3);ctx.restore();
  ctx.globalAlpha=0.2;ctx.strokeStyle='rgba(150,80,255,0.4)';ctx.lineWidth=1;
  const perpX=-sa,perpY=ca;
  for(let i=0;i<6;i++){
    const off=(i-2.5)*radius*0.5,sx=cx-ca*radius+perpX*off,sy=cy-sa*radius+perpY*off,ex=cx-ca*trailLen+perpX*off,ey=cy-sa*trailLen+perpY*off,amp=5*Math.sin(p*10+i*2);
    ctx.beginPath();ctx.moveTo(sx,sy);ctx.quadraticCurveTo((sx+ex)*0.5+perpX*amp,(sy+ey)*0.5+perpY*amp,ex,ey);ctx.stroke();
  }
  ctx.globalAlpha=1;
}
function drawSpeedLines(ctx,W,H,angle,intensity,p){
  if(intensity<=0.01)return;
  const cx=W*0.5,cy=H*0.5,ca=Math.cos(angle)*W*0.65,sa=Math.sin(angle)*W*0.65,perpX=-Math.sin(angle),perpY=Math.cos(angle);
  ctx.globalAlpha=0.08*intensity;ctx.strokeStyle='rgba(230,200,255,0.7)';
  for(let i=0;i<22;i++){
    const band=(i-11)*(H*0.03),jitter=Math.sin(p*10+i)*20;
    ctx.lineWidth=0.8+(i%3)*0.35;
    ctx.beginPath();ctx.moveTo(cx-ca+perpX*band,cy-sa+perpY*band);ctx.lineTo(cx+ca+perpX*band+jitter,cy+sa+perpY*band+jitter*0.25);ctx.stroke();
  }
  ctx.globalAlpha=1;
}

function drawCameraGhost(offset,W,H){
  const scale=Math.max(W/video.videoWidth,H/video.videoHeight),w=video.videoWidth*scale,h=video.videoHeight*scale;
  dist.save();dist.translate(W+offset,0);dist.scale(-1,1);dist.drawImage(video,(W-w)/2,(H-h)/2,w,h);dist.restore();
}
function renderDistortion(W,H){
  dist.clearRect(0,0,W,H);
  if(chromaticIntensity>0.01&&video.readyState>=2&&!reduced){
    const offset=chromaticIntensity*8;
    for(const [off,tint] of [[offset,'rgba(255,0,0,0.3)'],[-offset,'rgba(0,0,255,0.3)']]){
      dist.globalAlpha=chromaticIntensity*0.15;drawCameraGhost(off,W,H);
      dist.globalCompositeOperation='multiply';dist.fillStyle=tint;dist.fillRect(0,0,W,H);dist.globalCompositeOperation='source-over';
    }
    dist.globalAlpha=1;
  }
  if(state!==State.IDLE&&state!==State.COOLDOWN){
    const vg=dist.createRadialGradient(W/2,H/2,W*0.2,W/2,H/2,W*0.7);
    vg.addColorStop(0,'rgba(0,0,0,0)');vg.addColorStop(1,`rgba(0,0,0,${state>=State.CHARGING?0.5:0.25})`);
    dist.fillStyle=vg;dist.fillRect(0,0,W,H);
  }
  if(state===State.CHARGING||state===State.HOLDING||state===State.SHOOTING){
    const barH=H*CINEMATIC_BAR_MAX;
    if(barH>1){dist.globalAlpha=0.95;dist.fillStyle='rgba(0,0,0,0.95)';dist.fillRect(0,0,W,barH);dist.fillRect(0,H-barH,W,barH);dist.globalAlpha=1;}
  }
  if(state===State.SHOOTING&&!reduced){
    const age=(performance.now()/1000-shootStart)/BEAM_DUR;
    if(age<0.15){dist.globalAlpha=0.3*(1-age/0.15);dist.fillStyle='rgba(100,0,200,0.5)';dist.fillRect(0,0,W,H);dist.globalAlpha=1;}
  }
}

// State machine
const fingertipFocus=(tips,palm)=>tips.length>=3?{x:(tips[1].x+tips[2].x)*0.5,y:(tips[1].y+tips[2].y)*0.5}:palm;
const leftFocus=()=>fingertipFocus(leftTips,leftPalm);
const rightFocus=()=>fingertipFocus(rightTips,rightPalm);
function mergedFocus(){
  const l=leftFocus(),r=rightFocus();
  return l&&r?{x:(l.x+r.x)*0.5,y:(l.y+r.y)*0.5}:null;
}
function handDist(){
  const l=leftFocus(),r=rightFocus();
  if(!l||!r)return Infinity;
  const dx=l.x-r.x,dy=l.y-r.y;
  return Math.sqrt(dx*dx+dy*dy);
}

function updateState(dt,now){
  const d=handDist(), la=leftPalm&&leftSign, ra=rightPalm&&rightSign;
  switch(state){
    case State.IDLE:
      chromaticIntensity*=0.9;
      if(la&&ra)state=State.BOTH; else if(la)state=State.BLUE; else if(ra)state=State.RED;
      break;
    case State.BLUE:
      if(la&&ra)state=State.BOTH; else if(!la)state=State.IDLE;
      break;
    case State.RED:
      if(la&&ra)state=State.BOTH; else if(!ra)state=State.IDLE;
      break;
    case State.BOTH:
      if(!la||!ra){state=la?State.BLUE:ra?State.RED:State.IDLE;break;}
      if(d<MERGE_DIST){mergeCenter=mergedFocus()??mergeCenter;state=State.MERGING;mergeStart=now;}
      break;
    case State.MERGING:
      chromaticIntensity=Math.min(chromaticIntensity+dt*0.5,0.3);
      if(!la||!ra){state=State.IDLE;break;}
      if(d>MERGE_DIST*1.5){state=State.BOTH;break;}
      if(now-mergeStart>CHARGE_TIME*0.2){state=State.CHARGING;chargeProgress=0;}
      break;
    case State.CHARGING:
      chargeProgress=Math.min(chargeProgress+dt/CHARGE_TIME,1.0);
      chromaticIntensity=Math.min(0.3+chargeProgress*0.4,0.7);
      mergeCenter=mergedFocus()??mergeCenter;
      if((!la||!ra)&&chargeProgress<0.8){state=State.IDLE;chargeProgress=0;chromaticIntensity=0;break;}
      if(chargeProgress>=1.0){
        state=State.HOLDING;holdingHand='right';
        holdPurplePos={...(rightFocus()??mergeCenter)};
        holdArmed=false;
      }
      break;
    case State.HOLDING:{
      chromaticIntensity=Math.max(chromaticIntensity*0.98,0.35);
      const activeFocus=rightFocus();
      if(activeFocus){
        holdPurplePos.x+=(activeFocus.x-holdPurplePos.x)*0.25;
        holdPurplePos.y+=(activeFocus.y-holdPurplePos.y)*0.25;
      }
      const target=aimTarget(holdPurplePos),dir=aimDirection(holdPurplePos,target,innerWidth||1,innerHeight||1);
      aimAngle=Math.atan2(dir.y,dir.x);
      if(rightCrossFrames>=2)holdArmed=true;
      if(holdArmed&&rightReleaseFrames>=2)firePurple(now);
      if(!leftPalm&&!rightPalm){if(!lostSince)lostSince=now;if(now-lostSince>1.5)resetTechnique();}
      else lostSince=0;
      break;
    }
    case State.SHOOTING:{
      chromaticIntensity*=0.97;
      if(now-shootStart>=BEAM_DUR){state=State.COOLDOWN;cooldownStart=now;purpleSpherePos=null;}
      else if(purpleSpherePos){
        const shot=arena.shots.find(s=>s.type==='purple');
        if(shot){purpleSpherePos.x=shot.x;purpleSpherePos.y=shot.y;}
      }
      break;
    }
    case State.COOLDOWN:
      chromaticIntensity*=0.9;
      if(now-cooldownStart>=COOLDOWN_DUR)state=State.IDLE;
      break;
  }
}

function firePurple(now){
  if(state!==State.HOLDING)return;
  const W=innerWidth||1,H=innerHeight||1,target=aimTarget(holdPurplePos);
  if(!cast(arena,'purple',holdPurplePos,target,W,H))return;
  const dir=aimDirection(holdPurplePos,target,W,H);
  aimAngle=Math.atan2(dir.y,dir.x);
  state=State.SHOOTING;shootStart=now;flashIntensity=1;shakeIntensity=1;
  shootOrigin={...holdPurplePos};purpleSpherePos={...holdPurplePos};
  emitImpactBurst(holdPurplePos.x,holdPurplePos.y,250);
  releaseBurst=1;holdingHand=null;holdArmed=false;
}

function emitFrame(){
  if(isBlueState(state)&&leftPalm)emitVortex(leftPalm.x,leftPalm.y,6,PAL.blue,0.03,0.07,0.04,0.1,0.4,0.5,1,2.5,'blue',true);
  if(isRedState(state)&&rightPalm)emitRadial(rightPalm.x,rightPalm.y,5,PAL.red,0,0,0.08,0.2,0.25,0.4,1.5,3,'red');
  if((state===State.MERGING||state===State.CHARGING)&&leftPalm&&rightPalm){
    mergeCenter=mergedFocus()??mergeCenter;
    emitVortex(mergeCenter.x,mergeCenter.y,state===State.CHARGING?18:10,PAL.purple,0.04,0.14,0.1,0.22,0.2,0.5,1.5,4,'purple',false);
  }
  if(state===State.HOLDING){
    emitRadial(holdPurplePos.x,holdPurplePos.y,8,PAL.hold,0.02,0.04,0.01,0.03,0.3,0.6,1.5,3,'hold');
    emitVortex(holdPurplePos.x,holdPurplePos.y,5,PAL.purple,0.04,0.14,0.1,0.22,0.2,0.5,1.5,4,'purple',false);
  }
  if(state===State.SHOOTING&&purpleSpherePos){
    emitRadial(purpleSpherePos.x,purpleSpherePos.y,8,PAL.trail,0,0,0.02,0.06,0.4,0.8,2,5,'trail',-Math.cos(aimAngle)*0.05,-Math.sin(aimAngle)*0.05);
  }
}

function renderFX(){
  const W=fxC.width,H=fxC.height;
  fx.clearRect(0,0,W,H);
  drawTargets(fx,W,H);
  fx.globalCompositeOperation='lighter';
  if(isBlueState(state)&&leftPalm){drawBlueOrb(fx,W,H,leftPalm.x,leftPalm.y,leftSize,pulse);drawFingerThreads(fx,W,H,leftPalm,leftTips,'rgba(50,150,255,0.6)',pulse);}
  if(isRedState(state)&&rightPalm){drawRedOrb(fx,W,H,rightPalm.x,rightPalm.y,rightSize,pulse);drawFingerThreads(fx,W,H,rightPalm,rightTips,'rgba(255,80,50,0.6)',pulse);}
  fx.globalCompositeOperation='source-over';

  if(state===State.MERGING)drawPurpleVoid(fx,W,H,mergeCenter.x,mergeCenter.y,20,pulse,0.6);
  if(state===State.CHARGING){
    drawPurpleVoid(fx,W,H,mergeCenter.x,mergeCenter.y,20+40*Math.min(1,chargeProgress),pulse,Math.min(1,chargeProgress+0.3));
    if(leftPalm&&rightPalm){
      const cx=mergeCenter.x*W,cy=mergeCenter.y*H;
      fx.globalAlpha=0.3;fx.lineWidth=2;
      fx.strokeStyle='rgba(50,130,255,0.5)';fx.beginPath();fx.moveTo(leftPalm.x*W,leftPalm.y*H);fx.quadraticCurveTo(cx+15*Math.sin(pulse*6),cy-10*Math.cos(pulse*5),cx,cy);fx.stroke();
      fx.strokeStyle='rgba(255,60,40,0.5)';fx.beginPath();fx.moveTo(rightPalm.x*W,rightPalm.y*H);fx.quadraticCurveTo(cx-15*Math.sin(pulse*5),cy+10*Math.cos(pulse*6),cx,cy);fx.stroke();
      fx.globalAlpha=1;
    }
  }
  if(state===State.HOLDING){
    drawPurpleVoid(fx,W,H,holdPurplePos.x,holdPurplePos.y,55+5*Math.sin(pulse*4),pulse,1);
    drawAimLine(fx,W,H,holdPurplePos.x,holdPurplePos.y,aimAngle,pulse);
    if(rightPalm){
      const sx=rightPalm.x*W,sy=rightPalm.y*H,dx=holdPurplePos.x*W,dy=holdPurplePos.y*H;
      fx.globalAlpha=0.4;fx.strokeStyle='rgba(160,60,255,0.7)';fx.lineWidth=2;
      fx.beginPath();fx.moveTo(sx,sy);fx.quadraticCurveTo((sx+dx)*0.5+12*Math.sin(pulse*7),(sy+dy)*0.5+12*Math.cos(pulse*6),dx,dy);fx.stroke();
      fx.globalAlpha=1;
    }
    strokeArc(fx,holdPurplePos.x*W,holdPurplePos.y*H,(holdArmed?78:66)+Math.sin(pulse*7)*3,0,TWO_PI,holdArmed?0.45:0.2,holdArmed?'rgba(220,140,255,0.9)':'rgba(140,80,180,0.6)',holdArmed?2:1);
    fx.globalAlpha=1;
  }

  drawArena(fx,W,H);drawReticle(fx,W,H);
  fx.globalCompositeOperation='lighter';drawParticles(fx,W,H);fx.globalCompositeOperation='source-over';

  if(flashIntensity>0.01&&!reduced){
    fx.globalAlpha=flashIntensity*0.5;fx.fillStyle='rgba(255,255,255,1)';fx.fillRect(0,0,W,H);
    fx.globalAlpha=flashIntensity*0.3;fx.fillStyle='rgba(140,40,255,0.5)';fx.fillRect(0,0,W,H);
    flashIntensity*=0.88;fx.globalAlpha=1;
  }
  if(releaseBurst>0.01&&!reduced){
    const r=(1-releaseBurst)*260,ox=shootOrigin.x*W,oy=shootOrigin.y*H;
    strokeArc(fx,ox,oy,r,0,TWO_PI,releaseBurst*0.6,'rgba(235,210,255,0.9)',2.5);
    fx.globalAlpha=releaseBurst*0.28;fx.fillStyle='rgba(180,80,255,0.35)';
    fx.beginPath();fx.arc(ox,oy,r*0.5,0,TWO_PI);fx.fill();
    releaseBurst*=0.82;fx.globalAlpha=1;
  }
  if(shakeIntensity>0.01&&!reduced){
    const sx=(Math.random()-0.5)*shakeIntensity*25,sy=(Math.random()-0.5)*shakeIntensity*25;
    const t=`translate(${sx}px,${sy}px)`;
    fxC.style.transform=distC.style.transform=t;
    video.style.transform=`scaleX(-1) ${t}`;
    shakeIntensity*=0.92;
  }else{
    fxC.style.transform=distC.style.transform='';video.style.transform='scaleX(-1)';
    if(reduced)flashIntensity=shakeIntensity=releaseBurst=0;
  }
}

function renderHUD(){
  hud.clearRect(0,0,hudC.width,hudC.height);
  const [label,title,hint]=PHASE_LABELS[state];
  $('phaseLabel').textContent=label;$('phaseTitle').textContent=title;
  $('phaseHint').textContent=mode==='camera'&&state===State.HOLDING?'Purple follows your right-hand fingertips. Cross them to arm it, then uncross to release.':hint;
  const energy=state===State.CHARGING?Math.round(chargeProgress*100):state===State.HOLDING?100:state===State.SHOOTING?Math.max(0,Math.round(100*(1-(performance.now()/1000-shootStart)/BEAM_DUR))):state===State.BOTH?40:state===State.BLUE||state===State.RED?20:0;
  $('energyFill').style.width=energy+'%';$('energyValue').textContent=energy+'%';
  $('trackingStatus').textContent=(leftPalm||rightPalm)?`${Number(!!leftPalm)+Number(!!rightPalm)} HAND${leftPalm&&rightPalm?'S':''} TRACKED`:'SHOW BOTH HANDS';
  $('targetStats').textContent=`${arena.stats.purple} TARGET${arena.stats.purple===1?'':'S'} CLEARED`;
  $('aimStatus').textContent=state===State.HOLDING?'RIGHT-HAND AIM · CROSS THEN UNCROSS TO RELEASE':'RIGHT-HAND AIM · WAITING FOR PURPLE';
  document.body.dataset.phase=STATE_NAMES[state];
  document.body.dataset.shots=String(arena.shots.length);
}

function loop(){
  if(!running)return;
  const now=performance.now()/1000,dt=Math.min(now-lastTime,.05);
  lastTime=now;pulse+=dt;
  if(mode==='camera'&&handLandmarker&&video.readyState>=2&&video.currentTime!==lastVideoTime&&now-lastDetectionAt>=1/30){
    lastDetectionAt=now;lastTrackingAt=now;lastVideoTime=video.currentTime;
    try{processHands(handLandmarker.detectForVideo(video,performance.now()));}
    catch{exitSession();$('startStatus').textContent='Tracking stopped. Try practice, or reconnect your camera.';return;}
  }
  if(mode==='camera'&&now-lastTrackingAt>.3)processHands({landmarks:[]});
  updateState(dt,now);stepArena(arena,dt,innerWidth,innerHeight);emissionClock+=dt;
  if(emissionClock>=1/(reduced?30:60)){emitFrame();emissionClock=0;}
  updateParticles(dt);
  renderDistortion(fxC.width,fxC.height);renderFX();renderHUD();
  raf=requestAnimationFrame(loop);
}
function resetTechnique(){
  arena=createArena();
  while(particles.length)particlePool.push(particles.pop());
  state=State.IDLE;chargeProgress=0;holdArmed=false;holdingHand=null;
  flashIntensity=shakeIntensity=chromaticIntensity=releaseBurst=0;
  purpleSpherePos=null;lostSince=0;
  processHands({landmarks:[]});
}
function begin(){
  resetTechnique();mode='camera';running=true;lastVideoTime=-1;
  lastTrackingAt=performance.now()/1000;
  document.body.classList.add('camera');
  $('startup').hidden=true;$('sessionUI').hidden=false;$('exitBtn').hidden=false;
  $('modeLabel').textContent='LIVE TECHNIQUE';
  lastTime=performance.now()/1000;cancelAnimationFrame(raf);loop();
}
function exitSession(){
  attempt++;running=false;cancelAnimationFrame(raf);stopCamera();resetTechnique();
  document.body.classList.remove('camera');
  [dist,fx,hud].forEach(c=>c.clearRect(0,0,innerWidth,innerHeight));
  fxC.style.transform=distC.style.transform='';video.style.transform='scaleX(-1)';
  $('startup').hidden=false;$('sessionUI').hidden=true;$('exitBtn').hidden=true;
  $('startBtn').disabled=false;$('startStatus').textContent='Camera mode processes video in this browser; it does not record or upload it.';
  $('startBtn').focus();
}
$('startBtn').onclick=async()=>{
  const token=++attempt;let pendingStream=null,pendingTracker=null;
  const watchdog=setTimeout(()=>{if(token===attempt){attempt++;stopCamera();$('startBtn').disabled=false;$('startStatus').textContent='Camera setup timed out. Retry, or enter practice.';}},45000);
  $('startBtn').disabled=true;$('startStatus').textContent='Allow camera access. Your video stays in this browser.';
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('Camera needs localhost or HTTPS. Practice is always available.');
    pendingStream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720},facingMode:'user'},audio:false});
    if(token!==attempt){pendingStream.getTracks().forEach(t=>t.stop());return;}
    video.srcObject=pendingStream;await video.play();
    if(token!==attempt){pendingStream.getTracks().forEach(t=>t.stop());return;}
    $('startStatus').textContent='Loading hand tracking. First launch needs an internet connection…';
    pendingTracker=await initMediaPipe();
    if(token!==attempt){pendingTracker.close();pendingStream.getTracks().forEach(t=>t.stop());return;}
    handLandmarker=pendingTracker;begin();
  }catch(e){
    pendingStream?.getTracks().forEach(t=>t.stop());pendingTracker?.close();
    if(token===attempt){video.srcObject=null;$('startStatus').textContent=e.name==='NotAllowedError'?'Camera permission declined. You can still enter practice.':e.name==='NotFoundError'?'No camera found. Enter practice to wield the technique.':'Could not start camera tracking. Check your camera and connection, then retry or use practice.';}
  }finally{clearTimeout(watchdog);if(token===attempt)$('startBtn').disabled=false;}
};
$('exitBtn').onclick=exitSession;
window.addEventListener('pagehide',()=>{attempt++;running=false;cancelAnimationFrame(raf);stopCamera();});
window.addEventListener('pageshow',e=>{if(e.persisted)exitSession();});
document.addEventListener('visibilitychange',()=>{lastTime=performance.now()/1000;if(document.hidden&&running)resetTechnique();});

function aimTarget(origin){
  const dir=rightFingerDir, W=innerWidth||1, H=innerHeight||1;
  if(!dir)return {x:origin.x,y:origin.y-.35};
  const unit=aimDirection({x:0,y:0},dir,W,H);
  const dx=unit.x/W,dy=unit.y/H;
  const tx=Math.abs(dx)<1e-8?Infinity:((dx>0?.95:.05)-origin.x)/dx;
  const ty=Math.abs(dy)<1e-8?Infinity:((dy>0?.82:.2)-origin.y)/dy;
  let travel=420;
  if(tx>0&&tx<travel)travel=tx;
  if(ty>0&&ty<travel)travel=ty;
  if(travel<30)travel=30;
  return {x:origin.x+dx*travel,y:origin.y+dy*travel};
}
function drawTargets(ctx,W,H){
  ctx.font='8px monospace';ctx.textAlign='center';
  for(let i=0;i<arena.targets.length;i++){
    const t=arena.targets[i];if(t.dead)continue;
    const x=t.x*W,y=t.y*H,r=9+Math.sin(pulse*.7+t.id)*1.5;
    ctx.save();ctx.translate(x,y);ctx.rotate(Math.PI/4+Math.sin(pulse*.35+t.id)*.15);
    ctx.strokeStyle=t.hit?t.tint:'rgba(183,191,221,.55)';ctx.fillStyle=t.hit?t.tint+'22':'rgba(99,108,139,.12)';
    ctx.lineWidth=t.hit?2:1;ctx.fillRect(-r,-r,2*r,2*r);ctx.strokeRect(-r,-r,2*r,2*r);ctx.restore();
    ctx.fillStyle='rgba(190,196,218,.35)';ctx.fillText(String(t.id+1).padStart(2,'0'),x,y+25);
  }
}
function drawArena(ctx,W,H){
  for(const s of arena.shots){
    const cfg=TECHNIQUES[s.type],x=s.x*W,y=s.y*H;
    ctx.save();ctx.globalCompositeOperation='lighter';ctx.strokeStyle=cfg.color;ctx.lineWidth=s.type==='purple'?12:3;
    if(s.trail.length){ctx.globalAlpha=.25;ctx.beginPath();ctx.moveTo(s.trail[0].x*W,s.trail[0].y*H);for(const p of s.trail)ctx.lineTo(p.x*W,p.y*H);ctx.lineTo(x,y);ctx.stroke();}
    ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over';
    if(s.type==='blue'){
      drawBlueOrb(ctx,W,H,s.x,s.y,110/W,pulse);
      if(s.phase==='field'){
        const fade=Math.min(1,(cfg.duration-s.age)*2);ctx.strokeStyle=cfg.color;ctx.globalAlpha=.35*fade;
        for(let i=0;i<3;i++){const r=cfg.radius*(1-((s.age*.6+i/3)%1));ctx.beginPath();ctx.arc(x,y,r,0,TWO_PI);ctx.stroke();}
      }
    }else if(s.type==='red'){
      if(s.phase==='travel')drawRedOrb(ctx,W,H,s.x,s.y,100/W,pulse);
      else{const r=cfg.radius*Math.min(1,s.age/.35);ctx.globalAlpha=Math.max(0,1-s.age/cfg.duration);ctx.strokeStyle=cfg.color;ctx.lineWidth=4;ctx.beginPath();ctx.arc(x,y,r,0,TWO_PI);ctx.stroke();ctx.lineWidth=1;ctx.beginPath();ctx.arc(x,y,r*.72,0,TWO_PI);ctx.stroke();}
    }else{
      const ang=Math.atan2(s.dir.y,s.dir.x);
      drawTravelingSphere(ctx,W,H,s.x,s.y,52,pulse,Math.min(1,s.age*2),ang);
      if(!reduced)drawSpeedLines(ctx,W,H,ang,Math.max(0,.7-s.age),pulse);
    }
    ctx.restore();
  }
}
function drawReticle(ctx,W,H){
  if(state!==State.HOLDING)return;
  const origin=holdPurplePos,target=aimTarget(origin),color=TECHNIQUES.purple.color,x=target.x*W,y=target.y*H;
  ctx.save();ctx.strokeStyle=color;ctx.fillStyle=color;ctx.globalAlpha=.55;ctx.lineWidth=1;ctx.setLineDash([4,8]);
  ctx.beginPath();ctx.moveTo(origin.x*W,origin.y*H);ctx.lineTo(x,y);ctx.stroke();ctx.setLineDash([]);ctx.globalAlpha=.9;
  ctx.beginPath();ctx.arc(x,y,14,0,TWO_PI);ctx.moveTo(x-23,y);ctx.lineTo(x-8,y);ctx.moveTo(x+8,y);ctx.lineTo(x+23,y);ctx.moveTo(x,y-23);ctx.lineTo(x,y-8);ctx.moveTo(x,y+8);ctx.lineTo(x,y+23);ctx.stroke();
  ctx.font='9px monospace';ctx.textAlign='center';ctx.fillText('PURPLE TRAJECTORY',x,y+34);ctx.restore();
}
