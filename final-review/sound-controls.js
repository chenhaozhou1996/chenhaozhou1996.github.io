/* All media playback starts with an intentional click. */
(function () {
  function mediaFor(el) {return document.getElementById(el.getAttribute('data-sound-for') || el.getAttribute('data-skip-for'));}
  function oralGap(v) {
    if(!v || v.dataset.soundFilm!=='oral')return 0;
    const t=v.currentTime;
    return t>=211.55 && t<310 ? 310 : t>=331.40 && t<430 ? 430 : 0;
  }
  function status(v,message) {
    const s=document.getElementById(v.id+'-sound-status'); if(s)s.textContent=message;
  }
  function update(v) {
    const n=document.getElementById(v.id+'-quiet-note'); if(!n)return;
    const next=oralGap(v);n.hidden=!next;
    if(next){const t=n.querySelector('[data-next-voice]'); if(t)t.textContent=next===310?'5:10':'7:10';}
  }
  function start(v) {
    if(!v)return;
    v.defaultMuted=false;v.muted=false;
    if(v.volume===0){try{v.volume=0.7;}catch(_){}}
    document.querySelectorAll('video').forEach(o=>{if(o!==v&&!o.paused)o.pause()});
    if(v.ended)v.currentTime=0;
    const play=v.play(); status(v,'');
    if(play && play.catch)play.catch(()=>status(v,'Playback did not start. Try the original MP4 or the audio-only link below.'));
    update(v);
  }
  document.addEventListener('play',e=>{if(e.target.tagName==='VIDEO')e.target.dataset.soundPlaying='yes'},true);
  document.addEventListener('pause',e=>{if(e.target.tagName==='VIDEO'&&!e.target.error)e.target.dataset.soundPlaying='no'},true);
  document.addEventListener('error',e=>{
    const v=e.target;
    if(v.tagName!=='VIDEO'||!v.currentSrc||!v.currentSrc.split('?')[0].endsWith('.webm'))return;
    const link=document.getElementById(v.id+'-mp4');
    if(!link||!link.href)return;
    const t=v.currentTime, resume=v.dataset.soundPlaying==='yes'||v.dataset.soundClicked==='yes';
    v.src=link.href;
    v.addEventListener('loadedmetadata',()=>{if(Number.isFinite(t)&&t>0)v.currentTime=t;if(resume)start(v);},{once:true});
    v.load();
    status(v,'Switching to the original MP4 for this browser.');
  },true);
  document.addEventListener('click',e=>{
    const skip=e.target.closest('[data-skip-for]');if(skip){const v=mediaFor(skip),t=oralGap(v);if(t){v.currentTime=t;start(v);}return;}
    const btn=e.target.closest('[data-sound-for]');if(btn){const v=mediaFor(btn);if(v){v.dataset.soundClicked='yes';start(v);}}
  });
  for(const type of ['timeupdate','seeked','loadedmetadata','emptied'])document.addEventListener(type,e=>{if(e.target.tagName==='VIDEO')update(e.target);},true);
})();
