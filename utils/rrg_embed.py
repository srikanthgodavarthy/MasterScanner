"""Interactive Relative Rotation Graph, laid out like a sector-index RRG screen:

    left  : one checkbox row per sector, tinted by its CURRENT quadrant (RS-Ratio value + day %Chg)
    right : date-range header, VIEW Fit / Center / Max, zoom +/-, Play, Label toggle, and the chart with
            pastel Improving / Leading / Lagging / Weakening quadrants, trails, arrowheads and labels.

Everything after the first paint is client-side JavaScript (Plotly.js) -- ticking a sector, Play, Fit/Center/Max,
zoom and the colour mode never trigger a Streamlit rerun, so they cost the server nothing.

This module imports neither streamlit nor plotly: build_rrg_payload() turns utils.sector_rotation.compute_sector_rrg()
output into plain JSON-able data, and rrg_embed_html() returns one self-contained HTML string for
st.components.v1.html(). The only external script is Plotly.js (CDN by default).
"""
from __future__ import annotations

import json
import math
from typing import Optional

import pandas as pd

from utils.sector_colors import sector_color

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"

# Quadrant look (pastel background, saturated trail/arrow colour) -- same order compute_sector_rrg() sorts by.
RRG_QUADRANTS = {
    "Leading":   {"bg": "#b8dcb9", "trail": "#1e9e3a", "label": "LEADING"},
    "Weakening": {"bg": "#fcd9a6", "trail": "#f08c00", "label": "WEAKENING"},
    "Lagging":   {"bg": "#f3b9b9", "trail": "#d93025", "label": "LAGGING"},
    "Improving": {"bg": "#cdc1e4", "trail": "#7c4dcc", "label": "IMPROVING"},
}


def sector_day_change(df: Optional[pd.DataFrame], symbol_col: str = "Stock", chg_col: str = "%Chg",
                      sector_of=None) -> dict:
    """{sector: mean %Chg of its scanned stocks} (None when no usable quote). Equal-weighted, like the sector
    basket the RRG itself is built from."""
    if df is None or df.empty or symbol_col not in df.columns or chg_col not in df.columns:
        return {}
    if sector_of is None:
        from utils.sector_map import get_sector as sector_of
    w = pd.DataFrame({"s": df[symbol_col].astype(str).map(sector_of),
                      "c": pd.to_numeric(df[chg_col], errors="coerce")})
    g = w.dropna().groupby("s")["c"].mean()
    return {str(k): round(float(v), 2) for k, v in g.items() if math.isfinite(v)}


def build_rrg_payload(rrg_df: Optional[pd.DataFrame], day_chg: Optional[dict] = None, timeframe: str = "W") -> dict:
    """compute_sector_rrg() output -> JSON-able payload for the embed. Rows keep the incoming order (Leading,
    Weakening, Lagging, Improving, then distance from centre)."""
    sectors = []
    if rrg_df is not None and not rrg_df.empty:
        dists = [float(d) for d in rrg_df["Distance"] if d is not None and math.isfinite(float(d))]
        dmax = max(dists) if dists else 1.0
        for _, r in rrg_df.iterrows():
            trail = r["Trail"]
            if not trail or len(trail) < 2:
                continue
            name = str(r["Sector"])
            sectors.append({
                "name": name,
                "quadrant": str(r["Quadrant"]),
                "prev": str(r.get("PrevQuadrant", r["Quadrant"])),
                "xs": [float(p["rs_ratio"]) for p in trail],
                "ys": [float(p["rs_momentum"]) for p in trail],
                "dates": [str(p["date"]) for p in trail],
                "rr": float(r["RsRatio"]), "rm": float(r["RsMomentum"]),
                "dist": round(float(r["Distance"]) / dmax, 3) if dmax else 0.0,
                "stocks": int(r["StockCount"]),
                "chg": (day_chg or {}).get(name),
                "color": sector_color(name),
            })
    return {"tf": "D" if str(timeframe).upper().startswith("D") else "W",
            "quadrants": RRG_QUADRANTS, "sectors": sectors}


def rrg_embed_html(payload: dict, plotly_src: str = PLOTLY_CDN) -> str:
    """One self-contained HTML document (body 100% of the iframe height) for st.components.v1.html()."""
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return _TEMPLATE.replace("__PAYLOAD__", data).replace("__PLOTLY_SRC__", plotly_src)


_TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  *{box-sizing:border-box}
  html,body{height:100%;margin:0;background:transparent;font-family:Inter,"Segoe UI",system-ui,sans-serif;color:#1b1f23}
  #root{display:flex;height:100%;min-height:360px;border:1px solid #1e293b;border-radius:10px;overflow:hidden;background:#111826}
  #side{width:288px;flex:none;display:flex;flex-direction:column;border-right:1px solid #1e293b;background:#0e1420}
  #sidehead{display:flex;justify-content:space-between;align-items:center;padding:6px 10px;font-size:11px;color:#8b949e}
  #sidehead a{color:#58a6ff;cursor:pointer;margin-left:8px;text-decoration:none}
  #list{overflow:auto;flex:1}
  .row{display:flex;align-items:center;gap:8px;padding:7px 10px;font-size:12.5px;cursor:pointer;border-bottom:1px solid rgba(0,0,0,.08);user-select:none}
  .row input{margin:0;width:15px;height:15px;flex:none;accent-color:#1a73e8}
  .row .nm{flex:1;min-width:0;display:flex;align-items:center;gap:5px;font-weight:600}
  .row .nm .t{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
  .row .new{flex:none;font-size:9px;font-weight:700;border:1px solid #1b1f23;border-radius:3px;padding:0 3px;opacity:.7}
  .row .bar{width:5px;height:20px;display:flex;align-items:flex-end;flex:none}
  .row .bar i{display:block;width:5px;border-radius:1px}
  .row .rs{width:52px;text-align:right;font-variant-numeric:tabular-nums;flex:none}
  .row .chg{width:44px;text-align:right;font-variant-numeric:tabular-nums;flex:none;font-weight:600}
  .row.off{opacity:.45}
  .pos{color:#146c2e}.neg{color:#b42318}
  #foot{padding:6px 10px;font-size:10px;color:#8b949e;border-top:1px solid #1e293b}
  #main{flex:1;min-width:0;display:flex;flex-direction:column}
  #bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;padding:8px 12px;background:#0b111c;color:#e6edf3;font-size:12px;border-bottom:1px solid #1e293b}
  #range{font-weight:600;letter-spacing:.2px}
  .grp{display:flex;align-items:center;gap:8px;color:#8b949e}
  .btn{color:#58a6ff;cursor:pointer;background:none;border:0;padding:0;font:inherit}
  .btn.act{color:#fff;font-weight:700;text-decoration:underline}
  .ibtn{width:22px;height:22px;border:1px solid #30394a;border-radius:4px;color:#e6edf3;background:#151d2b;cursor:pointer;font-size:14px;line-height:1;padding:0}
  #play{color:#58a6ff;cursor:pointer;background:none;border:0;font:inherit;font-weight:600}
  label.lbl{display:flex;align-items:center;gap:6px;color:#e6edf3;cursor:pointer}
  #chartwrap{flex:1;min-height:0;position:relative}
  #chart{position:absolute;inset:0}
  #msg{position:absolute;inset:0;display:none;align-items:center;justify-content:center;color:#8b949e;font-size:13px;text-align:center;padding:20px}
  @media (max-width:760px){
    #root{flex-direction:column}
    #side{width:100%;max-height:34%;border-right:0;border-bottom:1px solid #1e293b}
    #bar{gap:4px 10px;font-size:11px}
  }
</style></head>
<body>
<div id="root">
  <div id="side">
    <div id="sidehead"><span>SECTORS</span><span><a id="all">All</a><a id="none">None</a></span></div>
    <div id="list"></div>
    <div id="foot">RS-Ratio &middot; day %Chg &middot; bar = distance from centre</div>
  </div>
  <div id="main">
    <div id="bar">
      <span id="range"></span>
      <span class="grp">VIEW:
        <button class="btn act" data-view="fit">Fit</button>
        <button class="btn" data-view="center">Center</button>
        <button class="btn" data-view="max">Max</button>
      </span>
      <span class="grp"><button class="ibtn" id="zin" title="Zoom in">+</button><button class="ibtn" id="zout" title="Zoom out">&minus;</button></span>
      <button id="play">Play &#9654;</button>
      <label class="lbl"><input type="checkbox" id="lab" checked> Label</label>
      <span class="grp">Colour:
        <button class="btn act" data-col="quadrant">Quadrant</button>
        <button class="btn" data-col="sector">Sector</button>
      </span>
    </div>
    <div id="chartwrap"><div id="chart"></div><div id="msg">Chart library failed to load &mdash; check your connection and reload.</div></div>
  </div>
</div>
<script src="__PLOTLY_SRC__"></script>
<script>
(function(){
  var P = __PAYLOAD__;
  var Q = P.quadrants, S = P.sectors;
  var MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  function fmtDate(iso){ var d=new Date(iso+"T00:00:00"); return isNaN(d)?iso:(d.getDate()+" "+MON[d.getMonth()]+" "+d.getFullYear()); }
  function hex2rgb(h){ h=h.replace("#",""); return [parseInt(h.substr(0,2),16),parseInt(h.substr(2,2),16),parseInt(h.substr(4,2),16)]; }
  function alpha(h,a){ var c=hex2rgb(h); return "rgba("+c[0]+","+c[1]+","+c[2]+","+a+")"; }
  function darken(h,f){ var c=hex2rgb(h).map(function(v){return Math.round(v*(1-f));}); return "rgb("+c[0]+","+c[1]+","+c[2]+")"; }

  var L = S.reduce(function(m,s){return Math.max(m,s.xs.length);},0);
  var state = {visible:{}, labels:true, colorBy:"quadrant", view:"fit", k:L, playing:false, timer:null};
  S.forEach(function(s){ state.visible[s.name]=true; });
  var gd = document.getElementById("chart");
  var listEl = document.getElementById("list");

  // ---------- left list ----------
  S.forEach(function(s,i){
    var q=Q[s.quadrant]||{bg:"#ddd",trail:"#888"};
    var row=document.createElement("label"); row.className="row"; row.style.background=q.bg; row.dataset.name=s.name;
    var chg=(s.chg===null||s.chg===undefined)?"\u2014":((s.chg>0?"+":"")+s.chg.toFixed(2));
    var cls=(s.chg===null||s.chg===undefined)?"":(s.chg>=0?"pos":"neg");
    row.innerHTML='<input type="checkbox" checked><span class="nm"></span><span class="bar"><i></i></span>'
      +'<span class="rs">'+s.rr.toFixed(2)+'</span><span class="chg '+cls+'">'+chg+'</span>';
    var nm=row.querySelector(".nm"); var t=document.createElement("span"); t.className="t"; t.textContent=s.name; nm.appendChild(t);
    if(s.prev!==s.quadrant){ var n=document.createElement("span"); n.className="new"; n.textContent="NEW"; nm.appendChild(n); }
    var bar=row.querySelector(".bar i"); bar.style.height=Math.max(18,Math.round(100*s.dist))+"%"; bar.style.background=q.trail;
    row.title=s.name+" \u2014 "+s.quadrant+" ("+s.prev+" \u2192 "+s.quadrant+")  RS-Ratio "+s.rr.toFixed(2)+", RS-Momentum "+s.rm.toFixed(2)+", "+s.stocks+" stocks";
    row.querySelector("input").addEventListener("change", function(e){ setVisible(s.name,e.target.checked); });
    row.addEventListener("mouseenter", function(){ hilite(i,true); });
    row.addEventListener("mouseleave", function(){ hilite(i,false); });
    listEl.appendChild(row);
  });

  // ---------- helpers ----------
  function colors(s){
    var q=Q[s.quadrant]||{trail:"#888"};
    if(state.colorBy==="quadrant") return {line:q.trail,dot:q.trail,arrow:q.trail,head:q.trail,ring:"#ffffff"};
    return {line:alpha(s.color,.85),dot:s.color,arrow:darken(s.color,.35),head:s.color,ring:q.trail};
  }
  function upto(s,k){ var n=Math.min(k,s.xs.length); return {x:s.xs.slice(0,n), y:s.ys.slice(0,n), d:s.dates.slice(0,n)}; }
  function hoverText(s,d,i){
    return "<b>"+s.name+"</b><br>"+s.prev+" \u2192 "+s.quadrant+"<br>RS-Ratio: "+s.xs[i].toFixed(2)+"<br>RS-Momentum: "+s.ys[i].toFixed(2)
      +"<br>Stocks: "+s.stocks+"<br>"+fmtDate(d);
  }
  function visibleSectors(){ return S.filter(function(s){return state.visible[s.name];}); }
  function points(list,k){
    var xs=[],ys=[]; list.forEach(function(s){ var u=upto(s,k); xs=xs.concat(u.x); ys=ys.concat(u.y); }); return {xs:xs,ys:ys};
  }

  function buildTraces(){
    var t=[];
    S.forEach(function(s){
      var u=upto(s,state.k), c=colors(s), vis=!!state.visible[s.name], n=u.x.length;
      t.push({x:u.x,y:u.y,mode:"lines+markers",line:{color:c.line,width:2,shape:"spline",smoothing:.6},
              marker:{size:4,color:c.dot},text:u.d.map(function(d,i){return hoverText(s,d,i);}),hoverinfo:"text",
              showlegend:false,visible:vis});
      t.push({x:u.x.slice(-2),y:u.y.slice(-2),mode:"markers",
              marker:{symbol:"arrow",size:n>=2?[0,14]:[0],color:c.arrow,angleref:"previous"},hoverinfo:"skip",showlegend:false,visible:vis});
      t.push({x:[u.x[n-1]],y:[u.y[n-1]],mode:state.labels?"markers+text":"markers",
              marker:{size:6,color:c.head,line:{color:c.ring,width:1}},text:[s.name],textposition:"top right",
              textfont:{color:"#1b1f23",size:11},hovertext:[hoverText(s,u.d[n-1],n-1)],hoverinfo:"text",showlegend:false,visible:vis,cliponaxis:false});
    });
    return t;
  }

  function quadShapes(){
    var B=1e4, sh=[];
    function rect(x0,x1,y0,y1,col){ return {type:"rect",xref:"x",yref:"y",x0:x0,x1:x1,y0:y0,y1:y1,fillcolor:col,line:{width:0},layer:"below"}; }
    sh.push(rect(100,B,100,B,Q.Leading.bg)); sh.push(rect(100,B,-B,100,Q.Weakening.bg));
    sh.push(rect(-B,100,-B,100,Q.Lagging.bg)); sh.push(rect(-B,100,100,B,Q.Improving.bg));
    sh.push({type:"line",xref:"x",yref:"y",x0:100,x1:100,y0:-B,y1:B,line:{color:"#2b3544",width:1.5},layer:"below"});
    sh.push({type:"line",xref:"x",yref:"y",x0:-B,x1:B,y0:100,y1:100,line:{color:"#2b3544",width:1.5},layer:"below"});
    return sh;
  }
  function quadLabels(){
    function a(x,y,xa,ya,t){ return {xref:"paper",yref:"paper",x:x,y:y,xanchor:xa,yanchor:ya,text:t,showarrow:false,font:{color:"#3b4655",size:12,family:"Inter,Segoe UI,sans-serif"}}; }
    return [a(.01,.985,"left","top",Q.Improving.label),a(.99,.985,"right","top",Q.Leading.label),
            a(.01,.015,"left","bottom",Q.Lagging.label),a(.99,.015,"right","bottom",Q.Weakening.label)];
  }

  // ---------- views ----------
  function ranges(mode){
    var vis=visibleSectors(), p=points(vis.length?vis:S,state.k), all=points(S,L);
    function span(xs,ys){ return {x0:Math.min.apply(null,xs),x1:Math.max.apply(null,xs),y0:Math.min.apply(null,ys),y1:Math.max.apply(null,ys)}; }
    if(mode==="fit"){
      var b=span(p.xs,p.ys), px=Math.max((b.x1-b.x0)*.14,.25), py=Math.max((b.y1-b.y0)*.14,.25);
      return {x:[b.x0-px,b.x1+px],y:[b.y0-py,b.y1+py]};
    }
    var src=(mode==="max")?all:p, dev=0.5;
    src.xs.forEach(function(v){dev=Math.max(dev,Math.abs(v-100));}); src.ys.forEach(function(v){dev=Math.max(dev,Math.abs(v-100));});
    dev*=(mode==="max")?1.5:1.18;
    return {x:[100-dev,100+dev],y:[100-dev,100+dev]};
  }
  function setView(mode){
    state.view=mode;
    document.querySelectorAll("[data-view]").forEach(function(b){b.classList.toggle("act",b.dataset.view===mode);});
    var r=ranges(mode); relayoutRanges(r.x,r.y);
  }
  var busy=false;
  function relayoutRanges(x,y){
    busy=true;
    Plotly.relayout(gd,{"xaxis.range":x,"yaxis.range":y}).then(function(){busy=false; placeLabels();});
  }
  function zoom(f){
    var fl=gd._fullLayout, xr=fl.xaxis.range.slice(), yr=fl.yaxis.range.slice();
    var cx=(xr[0]+xr[1])/2, cy=(yr[0]+yr[1])/2, hx=(xr[1]-xr[0])/2*f, hy=(yr[1]-yr[0])/2*f;
    state.view="custom"; document.querySelectorAll("[data-view]").forEach(function(b){b.classList.remove("act");});
    relayoutRanges([cx-hx,cx+hx],[cy-hy,cy+hy]);
  }

  // ---------- label de-collision (pixel space, greedy over 8 anchors) ----------
  var CH=[["top right",1,-1],["bottom right",1,1],["top left",-1,-1],["bottom left",-1,1],
          ["middle right",1,0],["middle left",-1,0],["top center",0,-1],["bottom center",0,1]];
  function rectFor(px,py,w,h,c){
    var dx=c[1],dy=c[2], x0,y0;
    x0 = dx>0 ? px+7 : dx<0 ? px-7-w : px-w/2;
    y0 = dy>0 ? py+6 : dy<0 ? py-6-h : py-h/2;
    return [x0,y0,x0+w,y0+h];
  }
  function hit(a,b){ return !(a[2]<b[0]||b[2]<a[0]||a[3]<b[1]||b[3]<a[1]); }
  function placeLabels(){
    var fl=gd._fullLayout; if(!fl||!fl.xaxis||!state.labels) return;
    var xa=fl.xaxis, ya=fl.yaxis, placed=[], idx=[], pos=[];
    var items=[];
    S.forEach(function(s,i){
      if(!state.visible[s.name]) return;
      var n=Math.min(state.k,s.xs.length);
      items.push({i:i,s:s,px:xa.l2p(s.xs[n-1]),py:ya.l2p(s.ys[n-1])});
    });
    items.sort(function(a,b){return a.py-b.py||a.px-b.px;});
    items.forEach(function(it){
      var w=it.s.name.length*6.3+4,h=13,best=CH[0],bestHits=1e9;
      for(var c=0;c<CH.length;c++){
        var r=rectFor(it.px,it.py,w,h,CH[c]), hits=0;
        placed.forEach(function(p){ if(hit(r,p)) hits++; });
        items.forEach(function(o){ if(o!==it && hit(r,[o.px-5,o.py-5,o.px+5,o.py+5])) hits++; });
        if(r[0]<0||r[2]>xa._length||r[1]<0||r[3]>ya._length) hits+=2;      // keep the label inside the plot
        if(hits<bestHits){bestHits=hits;best=CH[c]; if(hits===0) break;}
      }
      placed.push(rectFor(it.px,it.py,w,h,best)); idx.push(3*it.i+2); pos.push(best[0]);
    });
    if(idx.length) Plotly.restyle(gd,{textposition:pos},idx);
  }

  // ---------- state changes ----------
  function setVisible(name,on){
    state.visible[name]=on;
    var i=S.findIndex(function(s){return s.name===name;});
    Plotly.restyle(gd,{visible:on},[3*i,3*i+1,3*i+2]);
    var row=listEl.querySelector('[data-name="'+name.replace(/"/g,'\\"')+'"]');
    if(row){ row.classList.toggle("off",!on); row.querySelector("input").checked=on; }
    updateRange(); if(state.view!=="custom") setView(state.view); else placeLabels();
  }
  function hilite(i,on){
    if(!state.visible[S[i].name]||state.playing) return;
    Plotly.restyle(gd,{"line.width":on?4:2},[3*i]);
  }
  function updateRange(){
    var vis=visibleSectors(); if(!vis.length){document.getElementById("range").textContent="";return;}
    var k=Math.min(state.k,L);
    var first=vis.map(function(s){return s.dates[0];}).sort()[0];
    var last=vis.map(function(s){return s.dates[Math.min(k,s.dates.length)-1];}).sort().slice(-1)[0];
    document.getElementById("range").textContent=fmtDate(first)+" to "+fmtDate(last);
  }
  function recolor(){
    var lineC=[],dotC=[],arrC=[],headC=[],ringC=[],w=[];
    var idxL=[],idxA=[],idxH=[];
    S.forEach(function(s,i){
      var c=colors(s); idxL.push(3*i); idxA.push(3*i+1); idxH.push(3*i+2);
      lineC.push(c.line); dotC.push(c.dot); arrC.push(c.arrow); headC.push(c.head); ringC.push(c.ring); w.push(2);
    });
    Plotly.restyle(gd,{"line.color":lineC,"marker.color":dotC,"line.width":w},idxL);
    Plotly.restyle(gd,{"marker.color":arrC},idxA);
    Plotly.restyle(gd,{"marker.color":headC,"marker.line.color":ringC},idxH);
  }
  function drawStep(k){
    state.k=k;
    var xs=[],ys=[],ax=[],ay=[],hx=[],hy=[],txt=[],szs=[],idx1=[],idx2=[],idx3=[];
    S.forEach(function(s,i){
      var u=upto(s,k), n=u.x.length;
      xs.push(u.x); ys.push(u.y); txt.push(u.d.map(function(d,j){return hoverText(s,d,j);}));
      ax.push(u.x.slice(-2)); ay.push(u.y.slice(-2)); szs.push(n>=2?[0,14]:[0]);
      hx.push([u.x[n-1]]); hy.push([u.y[n-1]]);
      idx1.push(3*i); idx2.push(3*i+1); idx3.push(3*i+2);
    });
    Plotly.restyle(gd,{x:xs,y:ys,text:txt},idx1);
    Plotly.restyle(gd,{x:ax,y:ay,"marker.size":szs},idx2);
    Plotly.restyle(gd,{x:hx,y:hy},idx3);
    updateRange();
  }
  var playBtn=document.getElementById("play");
  function stopPlay(){ if(state.timer){clearInterval(state.timer);state.timer=null;} state.playing=false; playBtn.innerHTML="Play &#9654;"; }
  function play(){
    if(state.playing){ stopPlay(); return; }
    state.playing=true; playBtn.innerHTML="Pause &#10074;&#10074;";
    var k=(state.k>=L)?2:state.k; drawStep(k);
    state.timer=setInterval(function(){
      if(k>=L){ stopPlay(); placeLabels(); return; }
      k++; drawStep(k);
    },450);
  }

  // ---------- controls ----------
  document.querySelectorAll("[data-view]").forEach(function(b){b.addEventListener("click",function(){setView(b.dataset.view);});});
  document.querySelectorAll("[data-col]").forEach(function(b){b.addEventListener("click",function(){
    state.colorBy=b.dataset.col;
    document.querySelectorAll("[data-col]").forEach(function(x){x.classList.toggle("act",x===b);});
    recolor();
  });});
  document.getElementById("zin").addEventListener("click",function(){zoom(.8);});
  document.getElementById("zout").addEventListener("click",function(){zoom(1.25);});
  document.getElementById("lab").addEventListener("change",function(e){
    state.labels=e.target.checked;
    var idx=S.map(function(_,i){return 3*i+2;});
    Plotly.restyle(gd,{mode:idx.map(function(){return state.labels?"markers+text":"markers";})},idx);
    if(state.labels) placeLabels();
  });
  playBtn.addEventListener("click",play);
  function bulk(on){ S.forEach(function(s){ state.visible[s.name]=on; });
    var all=[]; S.forEach(function(s,i){all.push(3*i,3*i+1,3*i+2);});
    Plotly.restyle(gd,{visible:on},all);
    listEl.querySelectorAll(".row").forEach(function(r){ r.classList.toggle("off",!on); r.querySelector("input").checked=on; });
    updateRange(); if(on) setView(state.view==="custom"?"fit":state.view); }
  document.getElementById("all").addEventListener("click",function(){bulk(true);});
  document.getElementById("none").addEventListener("click",function(){bulk(false);});

  // ---------- first paint ----------
  if(!window.Plotly || !S.length){
    document.getElementById("msg").style.display="flex";
    if(!S.length) document.getElementById("msg").textContent="No sectors to plot yet.";
    return;
  }
  var r0=ranges("fit");
  var layout={margin:{l:8,r:44,t:6,b:22},paper_bgcolor:"#111826",plot_bgcolor:"#111826",hovermode:"closest",dragmode:"pan",
    showlegend:false,shapes:quadShapes(),annotations:quadLabels(),
    xaxis:{range:r0.x,showgrid:true,gridcolor:"rgba(0,0,0,.07)",zeroline:false,showline:false,tickfont:{color:"#8b949e",size:10},fixedrange:false},
    yaxis:{range:r0.y,showgrid:true,gridcolor:"rgba(0,0,0,.07)",zeroline:false,showline:false,side:"right",tickfont:{color:"#8b949e",size:10},fixedrange:false}};
  Plotly.newPlot(gd,buildTraces(),layout,{displayModeBar:false,responsive:true,scrollZoom:false,doubleClick:false}).then(function(){
    updateRange(); placeLabels();
    gd.on("plotly_relayout",function(ev){
      if(busy) return;
      if(ev&&(ev["xaxis.range[0]"]!==undefined||ev["yaxis.range[0]"]!==undefined)){   // user dragged
        state.view="custom"; document.querySelectorAll("[data-view]").forEach(function(b){b.classList.remove("act");});
        placeLabels();
      }
    });
    window.addEventListener("resize",function(){ Plotly.Plots.resize(gd).then(placeLabels); });
  });
  window.__rrg = {state:state, S:S, setView:setView, play:play, drawStep:drawStep, ranges:ranges};   // test hook
})();
</script></body></html>
"""
