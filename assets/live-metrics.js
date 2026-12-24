function(config) {
  const existing = window.__svStreamMetrics;
  if (existing?.key === config.key && !existing.stopped) { existing.config = config; existing.paint(); return; }
  existing?.stop();
  const meter = {
    key: config.key, config, peers: new Set(), hooks: [], videos: new Map(), frames:new Map(),
    peerListeners: new Map(), downloadButtons: new Map(), activePeer: null,
    backendSessionId: null, retiredBackendSessions: new Set(),
    captureSamples: new Map(), displaySamples: [], stopped: false, polling: false,
    browserSessionId: crypto.randomUUID(), latest: {},
  };
  window.__svStreamMetrics = meter;
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const cancelVideos = () => {
    meter.videos.forEach((state,video)=>{try{video.cancelVideoFrameCallback(state.callback);}catch(_){}});
    meter.videos.clear(); meter.displaySamples=[];
  };
  const retireBackend = () => {
    const root=document.getElementById('sv-browser-stream-metrics');
    for (const id of [meter.backendSessionId,root?.dataset.session]) {
      if (id) meter.retiredBackendSessions.add(id);
    }
    while (meter.retiredBackendSessions.size>64)
      meter.retiredBackendSessions.delete(meter.retiredBackendSessions.values().next().value);
    meter.backendSessionId=null;
    if (root?.dataset.key===meter.key) root.dataset.session='';
  };
  const currentBackend = root => {
    const candidate=root.dataset.session || null;
    if (candidate && !meter.retiredBackendSessions.has(candidate)) meter.backendSessionId=candidate;
    if (candidate && meter.retiredBackendSessions.has(candidate)) root.dataset.session='';
    root.dataset.browserSession=meter.browserSessionId;
    return meter.backendSessionId;
  };
  const trim = (list, now) => { while (list.length && list[0].time < now - 5000) list.shift(); };
  const displayRate = now => {
    trim(meter.displaySamples, now);
    if (meter.displaySamples.length < 2) return null;
    const first = meter.displaySamples[0], last = meter.displaySamples.at(-1);
    return now > first.time ? (last.frames - first.frames) * 1000 / (now - first.time) : null;
  };
  meter.paint = () => {
    const root = document.getElementById('sv-browser-stream-metrics');
    if (!root || root.dataset.key !== meter.key) return;
    currentBackend(root);
    const format = value => finite(value) ? value.toLocaleString(meter.config.language, {maximumFractionDigits:1}) : '—';
    for (const [selector,value] of [['[data-sv-capture-fps]',meter.latest.capture_fps],['[data-sv-display-fps]',meter.latest.display_fps]]) {
      const node=root.querySelector(selector), text=format(value);
      if (node && node.textContent!==text) node.textContent=text;
    }
    root.dataset.captureFps = finite(meter.latest.capture_fps) ? String(meter.latest.capture_fps) : '';
    root.dataset.displayFps = finite(meter.latest.display_fps) ? String(meter.latest.display_fps) : '';
    meter.downloadButtons.forEach((listener,button)=>{
      if (!button.isConnected) {button.removeEventListener('click',listener);meter.downloadButtons.delete(button);}
    });
    const button = root.querySelector('button');
    if (button && !meter.downloadButtons.has(button)) {
      const listener = () => {
        const currentRoot=document.getElementById('sv-browser-stream-metrics');
        if (meter.stopped || !currentRoot || currentRoot.dataset.key!==meter.key) return;
        const backendSession=currentBackend(currentRoot);
        const payload = {recorded_at:new Date().toISOString(), browser_session_id:meter.browserSessionId,
          backend_session_id:backendSession, model:meter.config.model,
          backend_session_link_status:backendSession ? 'current_server_session' : 'awaiting_server_session',
          source:'browser_WebRTC_getStats_and_requestVideoFrameCallback',
          capture_method:'media-source frames delta / stats time or framesPerSecond; unavailable fields stay null',
          display_method:'remote video presentedFrames / monotonic wall time, five-second window; includes repeated analyzed images',
          physical_camera_verified:false, metrics:meter.latest};
        const url = URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));
        const link = document.createElement('a'); link.href=url; link.download='safevision-browser-fps.json'; link.click();
        setTimeout(()=>URL.revokeObjectURL(url),1000);
      };
      button.addEventListener('click',listener); meter.downloadButtons.set(button,listener);
    }
  };
  const bindVideo = video => {
    const stream = video.srcObject;
    if (!stream || !video.requestVideoFrameCallback) return;
    const peer=meter.activePeer;
    if (!peer || ['closed','failed'].includes(peer.connectionState)) return;
    let remoteIds;try{remoteIds=new Set(peer.getReceivers().map(r=>r.track?.id));}catch(_){return;}
    if (!stream.getVideoTracks().some(track=>remoteIds.has(track.id))) return;
    const old = meter.videos.get(video);
    if (old?.stream === stream && old.generation===meter.browserSessionId) return;
    if (old) video.cancelVideoFrameCallback(old.callback);
    const state = {stream, callback:null, lastPresented:null, total:0,generation:meter.browserSessionId};
    meter.videos.set(video,state); meter.displaySamples=[];
    const callback = (_, metadata) => {
      if (meter.stopped || state.generation!==meter.browserSessionId || !video.isConnected || video.srcObject !== state.stream) return;
      const now = performance.now();
      if (state.lastPresented !== null && metadata.presentedFrames >= state.lastPresented)
        state.total += metadata.presentedFrames - state.lastPresented;
      state.lastPresented = metadata.presentedFrames;
      meter.displaySamples.push({time:now,frames:state.total}); trim(meter.displaySamples,now);
      meter.latest.display_frames_observed = state.total;
      state.callback = video.requestVideoFrameCallback(callback);
    };
    state.callback=video.requestVideoFrameCallback(callback);
  };
  const hook = frame => {
    let w; try { w=frame.contentWindow; if (!w?.RTCPeerConnection || !frame.contentDocument?.body) return; } catch (_) { return; }
    if (!meter.hooks.some(item=>item.window===w && w.RTCPeerConnection===item.wrapper)) {
      const original=w.RTCPeerConnection;
      const wrapper=new Proxy(original,{construct(target,args,newTarget){
        const pc=Reflect.construct(target,args,newTarget);
        if (meter.stopped) return pc;
        retireBackend();cancelVideos();
        meter.activePeer=pc;
        meter.peers.add(pc); meter.browserSessionId=crypto.randomUUID();
        meter.polling=false;
        meter.captureSamples.clear(); meter.displaySamples=[]; meter.latest={};
        const stateChanged=()=>{
          if (['closed','failed'].includes(pc.connectionState)) {
            meter.peers.delete(pc);meter.captureSamples.delete(pc);
            pc.removeEventListener('connectionstatechange',stateChanged);meter.peerListeners.delete(pc);
            if (meter.activePeer===pc) {retireBackend();cancelVideos();meter.activePeer=null;}
          }
          if (meter.activePeer===pc || !meter.activePeer) {
            meter.latest={...meter.latest,capture_fps:null,display_fps:null,capture_frames_reported:null,
              connected:pc.connectionState==='connected'};
            meter.paint();
          }
        };
        pc.addEventListener('connectionstatechange',stateChanged);meter.peerListeners.set(pc,stateChanged);
        meter.paint();
        return pc;
      }});
      w.RTCPeerConnection=wrapper; meter.hooks.push({frame,window:w,original,wrapper});
    }
    frame.contentDocument.querySelectorAll('video').forEach(bindVideo);
  };
  const bindFrame = frame => {
    if (!meter.frames.has(frame)) {
      const onLoad=()=>hook(frame);frame.addEventListener('load',onLoad);meter.frames.set(frame,onLoad);
    }
    hook(frame);
  };
  meter.sample = async () => {
    if (meter.stopped || meter.polling) return;
    const root=document.getElementById('sv-browser-stream-metrics');
    if (!root || root.dataset.key !== meter.key) { meter.stop(); return; }
    meter.polling=true;
    const generation=meter.browserSessionId;
    try {
      meter.frames.forEach((listener,frame)=>{
        if (!frame.isConnected) {frame.removeEventListener('load',listener);meter.frames.delete(frame);}
      });
      meter.hooks=meter.hooks.filter(item=>{
        if (item.frame.isConnected) return true;
        try{if(item.window.RTCPeerConnection===item.wrapper)item.window.RTCPeerConnection=item.original;}catch(_){}
        return false;
      });
      meter.videos.forEach((state,video)=>{if(!video.isConnected || video.srcObject!==state.stream){
        try{video.cancelVideoFrameCallback(state.callback);}catch(_){}meter.videos.delete(video);}});
      document.querySelectorAll('iframe[title*=webrtc]').forEach(bindFrame);
      let capture=null, sourceFrames=null;
      const pc=meter.activePeer;
      const connected=!!pc && pc.connectionState==='connected';
      if (connected) {
        const reports=await pc.getStats();
        if (meter.stopped || meter.activePeer!==pc || meter.browserSessionId!==generation) return;
        let samples=meter.captureSamples.get(pc);
        if (!samples) {samples=new Map();meter.captureSamples.set(pc,samples);}
        for (const report of reports.values()) {
          if (report.type!=='media-source' || report.kind!=='video') continue;
          let rate=finite(report.framesPerSecond) ? report.framesPerSecond : null;
          const previous=samples.get(report.id);
          if (finite(report.frames) && previous && report.timestamp>previous.time && report.frames>=previous.frames)
            rate=(report.frames-previous.frames)*1000/(report.timestamp-previous.time);
          if (finite(report.frames)) {
            sourceFrames=report.frames;
            samples.set(report.id,{frames:report.frames,time:report.timestamp});
          }
          if (finite(rate)) capture=rate;
        }
      }
      const now=performance.now();
      meter.latest={...meter.latest,capture_fps:connected ? capture : null,
        display_fps:connected ? displayRate(now) : null,capture_frames_reported:sourceFrames,
        connected,stats_available:connected,document_visible:document.visibilityState==='visible', sampled_at:new Date().toISOString()};
      meter.paint();
    } catch (_) {
      if (!meter.stopped && meter.browserSessionId===generation) {
        meter.latest={...meter.latest,capture_fps:null,display_fps:null,capture_frames_reported:null,
          connected:meter.activePeer?.connectionState==='connected', sampled_at:new Date().toISOString(),
          stats_available:false};
        meter.paint();
      }
    }
    finally { if(meter.browserSessionId===generation) meter.polling=false; }
  };
  meter.stop = () => {
    if (meter.stopped) return;
    meter.stopped=true; clearInterval(meter.interval); meter.observer?.disconnect();
    cancelVideos();
    meter.hooks.forEach(item=>{try{if(item.window.RTCPeerConnection===item.wrapper)item.window.RTCPeerConnection=item.original;}catch(_){}});
    meter.frames.forEach((listener,frame)=>frame.removeEventListener('load',listener));meter.frames.clear();
    meter.peerListeners.forEach((listener,pc)=>pc.removeEventListener('connectionstatechange',listener));
    meter.downloadButtons.forEach((listener,button)=>button.removeEventListener('click',listener));
    meter.peerListeners.clear();meter.downloadButtons.clear();meter.captureSamples.clear();
    meter.hooks=[];meter.peers.clear();meter.activePeer=null;
  };
  meter.observer=new MutationObserver(()=>{
    const root=document.getElementById('sv-browser-stream-metrics');
    if (!root || root.dataset.key!==meter.key) { meter.stop(); return; }
    document.querySelectorAll('iframe[title*=webrtc]').forEach(bindFrame);meter.paint();
  });
  meter.observer.observe(document.body,{childList:true,subtree:true});
  meter.interval=setInterval(meter.sample,1000);meter.sample();meter.paint();
}
