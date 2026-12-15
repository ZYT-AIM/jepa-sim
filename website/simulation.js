(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const names = ["Bend", "Lane change", "Merge", "Braking", "Overtake", "Slalom"];
  const smooth = u => (1 - Math.cos(Math.PI * Math.max(0, Math.min(1,u)))) / 2;
  function drawRoad(canvas,t,scene,speed,steer,stage) {
    const ctx = canvas.getContext("2d"), hero = !!stage, top = canvas.id === "bev";
    if (hero && canvas.width !== 1600) { canvas.width = 1600; canvas.height = 900; }
    const w = canvas.width, h = canvas.height;
    const bend = z => scene === 0 ? 6*Math.cos(z/22) : 0;
    const lane = z => {
      const u = z/10;
      const shift = 3.6*smooth((u-1)/3);
      return bend(z) + steer*z*z/4700 +
        [0,shift,0,0,shift-3.6*smooth((u-4)/3),1.5*Math.sin(u*1.4)][scene];
    };
    const z0 = t*speed, x0 = lane(z0);
    const angle = Math.atan((lane(z0+.1)-lane(z0-.1))/.2);
    const ca = Math.cos(angle), sa = Math.sin(angle);
    const horizon = h*.32, center = hero ? w*.67 : w*.5;
    function project(x,z,y=0) {
      const a = (x-x0)*ca-(z-z0)*sa, b = (z-z0)*ca+(x-x0)*sa;
      if (top) return [130+b*13, h/2+a*13];
      const f = w*.72/Math.max(.6,b);
      return [center+a*f,horizon+(1.8-y)*f];
    }
    function path(points,color,width=0) {
      ctx.beginPath();
      points.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
      if (width) { ctx.strokeStyle=color; ctx.lineWidth=width; ctx.stroke(); }
      else { ctx.fillStyle=color; ctx.fill(); }
    }
    const sky = ctx.createLinearGradient(0,0,0,h);
    sky.addColorStop(0,"#071b33"); sky.addColorStop(.32,"#39789b"); sky.addColorStop(1,"#091526");
    ctx.fillStyle=top ? "#09192a" : sky; ctx.fillRect(0,0,w,h);
    if (!top) {
      ctx.fillStyle="#143552";
      for (let i=0;i<76;i++) {
        const height = (2+Math.sin(i*3.8)+Math.cos(i*.67))*h*.049;
        ctx.fillRect(i*w/75,horizon-height,w/74,height+20);
      }
    }
    const start = Math.floor(z0)-(top ? 16 : 0);
    for (let z=start+100;z>=start;z--) {
      const at = (a,d,y=0) => project(bend(z+d)+a,z+d,y);
      path([at(-6,0),at(6,0),at(6,1),at(-6,1)],"#192e46");
      for (const a of [-5.5,-1.8,1.8,5.5]) {
        if (Math.abs(a)>2 || z%5<2) path([at(a,0),at(a,1)],"#98c1db",top ? 2 : Math.max(1,24/Math.max(1,z-z0)));
      }
      if (!top && z%8===0) for (const a of [-6,6]) {
        path([at(a,0),at(a,0,3.6),at(a*.84,0,3.6)],"#94bdd5",2);
        path([at(a,0,3.6),at(a*.84,0,3.6)],"#e4f7ff",4);
      }
      if (stage==="predict") path([at(-6,0),at(6,0)],"#469cda77",1);
    }
    if (stage!=="observe") {
      const route = Array.from({length:61},(_,i) => z0+2+i*.46);
      path(route.map(z=>project(lane(z),z)),"#40baff",top?5:8);
    }
    function car(x,z,color) {
      const p=(a,d,y=0)=>project(x+a,z+d,y);
      if (top) {
        path([p(-.93,-2),p(.93,-2),p(.93,2),p(-.93,2)],color);
        path([p(-.8,.4),p(.8,.4),p(.7,1.1),p(-.7,1.1)],"#143352");
      } else {
        if (z-z0<3) return;
        path([p(-1,-2),p(1,-2),p(1,-2,1),p(.75,-2,1.55),p(-.75,-2,1.55),p(-1,-2,1)],color);
        path([p(-.82,-2,1),p(.82,-2,1),p(.65,-2,1.45),p(-.65,-2,1.45)],"#102741");
        for(const a of [-.92,.52]) path([p(a,-2,.65),p(a+.4,-2,.65)],"#ff826a",4);
        if(stage==="predict") path([p(-1.15,-2),p(1.15,-2),p(1.15,-2,1.8),p(-1.15,-2,1.8),p(-1.15,-2)],"#55ffe1",2);
      }
    }
    const actors = [[42+t*8,-3.6],[26+t*9,3.6],[20+t*9,0]];
    if(scene===2) actors[1]=[18+t*10,3.6*(1-smooth((t-1)/4))];
    if(scene===3) actors[2]=[24+10*t-.62*t*t,0];
    if(scene===4) actors[2]=[18+t*5,0];
    actors.sort((a,b)=>b[0]-a[0]).forEach(([z,x])=>car(bend(z)+x,z,"#7adbc8"));
    if (top) car(x0,z0,"#329bff");
  }
  window.drawRoad=drawRoad;
  let scene=0, playing=false, last=0, frame;
  const time=$("time"), play=$("play"), repeat=$("repeat");
  function paint(){
    for(const view of ["front","bev"]) drawRoad($(view),+time.value,scene,+$("speed").value,+$("steer").value);
    $("clock").value=(+time.value).toFixed(1)+" / 6 s";
    $("km").value=Math.round(3.6*$("speed").value)+" km/h";
  }
  function tick(now){
    let t=+time.value+(last ? Math.min(now-last,100)/1000 : 0);
    last=now;
    if(t>=6 && repeat.getAttribute("aria-pressed")==="true") t=0;
    time.value=t; paint();
    if(t>=6) pause(); else frame=requestAnimationFrame(tick);
  }
  function pause(){ cancelAnimationFrame(frame); playing=false; play.textContent="Play"; }
  play.onclick=()=>{
    if(playing) return pause();
    if(+time.value>=6) time.value=0;
    playing=true; last=0; play.textContent="Pause"; frame=requestAnimationFrame(tick);
  };
  repeat.onclick=()=>repeat.setAttribute("aria-pressed",repeat.getAttribute("aria-pressed")!=="true");
  $("reset").onclick=()=>{pause();time.value=0;$("speed").value=10;$("steer").value=0;paint();};
  names.forEach((name,i)=>{
    const button=document.createElement("button");
    button.textContent=name; button.setAttribute("aria-pressed",i===0);
    button.onclick=()=>{
      scene=i; $("reset").click();
      for(const b of $("cases").children) b.setAttribute("aria-pressed",b===button);
    };
    $("cases").append(button);
  });
  for(const key of ["time","speed","steer"]) $(key).oninput=paint;
  paint();
})();
