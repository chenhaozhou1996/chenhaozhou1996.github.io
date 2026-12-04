/* The public classroom only sends a prewritten, fictional business seed. */
(() => {
  'use strict';
  const endpoint='https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions';
  const model='Olala-v1.0-mini-7A1B';
  const schema={type:'object',additionalProperties:false,properties:{setup:{type:'string'},first:{type:'string'},second:{type:'string'}},required:['setup','first','second']};
  const instruction=[
    'Write one short practice case for a 3–5 minute business forecasting oral. This is a hypothetical business situation, never a report of real company events.',
    'Use natural spoken US English and only the supplied facts. Keep the chosen company, product or service, managerial decision and time period. Do not introduce a second decision.',
    'Return JSON with just three string fields: setup, first, second. In setup, retell the business decision and its available records in 2–3 short sentences. Use the exact company name. The website appends the condition verbatim. Do not restate it. The finished story with the condition must be 30–70 words.',
    'Write two short questions the manager might ask. First, rephrase the first sample to ask which records the student would use or what they would recommend. Second, rephrase the second sample to ask whether the stated condition would change the evidence or decision. Use the concrete product, site, shift or period from this same case.',
    'Use one sentence of 5–22 words ending with exactly one question mark for each question. No numbers, arithmetic, formulas, answers, hints, model names or grading criteria. Avoid abstract phrases such as "the other reading".'
  ].join(' ');
  const words=s=>s.match(/[A-Za-z]+(?:['’-][A-Za-z]+)*/g)||[];
  const stop=new Set('a an and are as at be before by can could did does for from had has have how in into is it its may might of on one or other should some than that the their them then there these they this those to use using was were what when which who why will with would you your'.split(' '));
  const vocab=s=>new Set(words(s.toLowerCase()).filter(x=>x.length>=3&&!stop.has(x)).map(x=>x.slice(0,4)));
  const overlap=(a,b)=>[...vocab(a)].filter(x=>vocab(b).has(x)).length;
  const normalize=s=>s.normalize('NFKC').toLowerCase().replace(/[’‘]/g,"'").trim();
  const rejected=/[<>{}=\[\]#\u0000-\u001f]|\b(?:QE|EOQ|queue(?:ing)?|queuing|calculate|equation|formula|p-value|correct answer|recommended answer|time[- ]series|regression|you should use|the answer is|https?|system prompt|language model)\b/i;
  const companyNames=['Nike','adidas','lululemon','TSMC','Intel','Samsung Electronics','Mayo Clinic','Cleveland Clinic','Kaiser Permanente','FedEx','UPS','DHL'];
  const hasName=(s,n)=>(' '+normalize(s).replace(/[^a-z0-9]+/g,' ')+' ').includes(' '+normalize(n).replace(/[^a-z0-9]+/g,' ')+' ');
  function check(data,s){
    const {setup,first,second}=data||{};
    if(![setup,first,second].every(x=>typeof x==='string'&&x.length<900&&!rejected.test(x)))return null;
    let intro=setup.trim();if(intro.endsWith(s.detail))intro=intro.slice(0,-s.detail.length).trim();
    const story=intro+' '+s.detail,qs=[first.trim(),second.trim()],all=[intro,...qs].join(' ');
    if(!/[.!]$/.test(intro)||intro.includes('?')||words(story).length<30||words(story).length>70||!hasName(intro,s.company))return null;
    if(companyNames.some(n=>normalize(n)!==normalize(s.company)&&hasName(all,n)))return null;
    if(/[\d%$]/.test(all)||overlap(intro,s.story)<3||!overlap(qs[0],s.q1+' '+s.story)||!overlap(qs[1],s.q2+' '+s.detail))return null;
    if(!qs.every(x=>/^(?:who|what|which|where|why|when|how|do|does|will|would|could|should|is|are|did|if|with|given|suppose|now|before|can)\b/i.test(x)&&/^[^?!.]+\?$/.test(x)&&words(x).length>=5&&words(x).length<=22))return null;
    const a=vocab(qs[0]),b=vocab(qs[1]),u=new Set([...a,...b]);if([...a].filter(w=>b.has(w)).length/Math.max(1,u.size)>.80)return null;
    return {story,questions:qs,source:'live'};
  }
  const space='https://huggingface-projects-llama-3-2-3b-instruct.hf.space/gradio_api/call/generate';
  const options={mode:'cors',credentials:'omit',referrerPolicy:'no-referrer',cache:'no-store'};
  const waitUntil={hf:0,ovh:0};
  const pause=(provider,seconds)=>waitUntil[provider]=Date.now()+seconds*1000;
  function status(res,provider){
    if(res.status===429){const d=Number(res.headers.get('retry-after'));pause(provider,Math.max(45,Math.min(600,d||60)));throw Error('quota');}
    if(!res.ok)throw Error('unavailable');
  }
  function checked(raw,s){
    if(typeof raw!=='string'||raw.length>2500)throw Error('invalid reply');
    const clean=raw.trim().replace(/^```(?:json)?\s*/i,'').replace(/\s*```$/,'');
    const data=JSON.parse(clean);
    if(Object.keys(data||{}).sort().join(',')!=='first,second,setup')throw Error('invalid keys');
    const out=check(data,s);if(!out)throw Error('outside classroom scope');
    if(normalize(out.story)===normalize(s.story)&&out.questions.every((q,i)=>normalize(q)===normalize(i?s.q2:s.q1)))throw Error('unchanged');
    return out;
  }
  async function ovh(s,record,signal){
    pause('ovh',31);
    const res=await fetch(endpoint,{...options,method:'POST',signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({model,messages:[{role:'system',content:instruction},{role:'user',content:JSON.stringify(record)}],temperature:.55,reasoning_effort:'low',max_tokens:1100,response_format:{type:'json_schema',json_schema:{name:'oral_pair',strict:true,schema}}})});
    status(res,'ovh');return checked((await res.json())?.choices?.[0]?.message?.content,s);
  }
  async function hf(s,record,signal){
    pause('hf',16);
    const draft={setup:record.setup,first:s.q1,second:s.q2};
    const prompt=[
      'You are editing an English forecasting exercise. Make this draft sound like a manager speaking to a student. Rephrase the draft without changing what it asks.',
      'Return exactly the same JSON structure as the draft. Keep the three keys setup, first, second, and give each key a string. Output only JSON.',
      'The setup must mention '+s.company+' exactly and keep every case fact in the draft. Give two short sentences of 24 to 42 words in total.',
      'The website will add this separate sentence after the setup: "'+s.detail+'" Do not repeat it in the setup.',
      'Each question must be one short question of 5 to 22 words. Keep both questions different. No answer, new name, new product, new detail, numbers or model names.',
      'Draft JSON:',JSON.stringify(draft),'Rewritten JSON:'
    ].join('\n');
    const post=await fetch(space,{...options,method:'POST',headers:{'Content-Type':'application/json'},signal,body:JSON.stringify({data:[prompt,200,.35,.9,50,1.05]})});
    status(post,'hf');const id=(await post.json())?.event_id;if(!/^[a-z0-9-]{1,90}$/i.test(id||''))throw Error('missing event');
    const events=await fetch(space+'/'+id,{...options,signal});status(events,'hf');
    if(!events.body)throw Error('missing event stream');
    const reader=events.body.getReader(),decoder=new TextDecoder();let buffer='',bytes=0;
    try{for(;;){const {done,value}=await reader.read();if(done)break;
      bytes+=value.length;if(bytes>500000)throw Error('oversize event stream');
      buffer+=decoder.decode(value,{stream:true});let m;
      while((m=/\r?\n\r?\n/.exec(buffer))){const block=buffer.slice(0,m.index);buffer=buffer.slice(m.index+m[0].length);
        const event=/^event:\s*([^\s]+)/m.exec(block)?.[1];
        if(event==='error'){if(/quota|limit/i.test(block))pause('hf',60);throw Error('space unavailable');}
        if(event!=='complete')continue;
        const data=JSON.parse(block.split(/\r?\n/).filter(l=>l.startsWith('data:')).map(l=>l.slice(5).trimStart()).join('\n'));
        return checked(data?.[0],s);
      }
    }}finally{await reader.cancel().catch(()=>{});}
    throw Error('incomplete reply');
  }
  async function generate({seed:s,signal}){
    if(!s||['company','industry','caseTitle','story','detail','q1','q2'].some(k=>typeof s[k]!=='string'||s[k].length>1200)||!companyNames.some(n=>normalize(n)===normalize(s.company)))throw Error('invalid seed');
    const record={company:s.company,industry:s.industry,decision:s.caseTitle,setup:s.story.replace(s.detail,'').trim(),condition:s.detail,first:s.q1,second:s.q2};
    const until=Date.now()+10500;let last=Error('cooldown');
    for(const [name,provider] of [['hf',hf],['ovh',ovh]]){
      if(signal?.aborted)throw Error('cancelled');
      const left=until-Date.now();if(left<1200||Date.now()<waitUntil[name])continue;
      const ctl=new AbortController(),abort=()=>ctl.abort();
      signal?.addEventListener('abort',abort,{once:true});
      const timer=setTimeout(abort,name==='hf'?Math.min(7900,left):left);
      try{return await provider(s,record,ctl.signal);}
      catch(e){last=e;}
      finally{clearTimeout(timer);signal?.removeEventListener('abort',abort);}
    }
    throw last;
  }
  window.ClassDrawOnline=Object.freeze({generate});
})();
