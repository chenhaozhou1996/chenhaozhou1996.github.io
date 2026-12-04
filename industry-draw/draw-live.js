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
  let nextRequest=0;
  async function generate({seed:s,signal}){
    if(!s||['company','industry','caseTitle','story','detail','q1','q2'].some(k=>typeof s[k]!=='string'||s[k].length>1200))throw Error('invalid seed');
    if(Date.now()<nextRequest)throw Error('cooldown');
    nextRequest=Date.now()+31000;
    const record={company:s.company,industry:s.industry,decision:s.caseTitle,setup:s.story.replace(s.detail,'').trim(),condition:s.detail,first:s.q1,second:s.q2};
    const res=await fetch(endpoint,{method:'POST',mode:'cors',credentials:'omit',referrerPolicy:'no-referrer',cache:'no-store',signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({model,messages:[{role:'system',content:instruction},{role:'user',content:JSON.stringify(record)}],temperature:.55,reasoning_effort:'low',max_tokens:1100,response_format:{type:'json_schema',json_schema:{name:'oral_pair',strict:true,schema}}})});
    if(res.status===429){const delay=Number(res.headers.get('retry-after'));nextRequest=Date.now()+1000*Math.max(45,Math.min(600,delay||60));throw Error('quota')}
    if(!res.ok)throw Error('unavailable');
    const env=await res.json(),raw=env?.choices?.[0]?.message?.content;if(typeof raw!=='string'||raw.length>2400)throw Error('invalid reply');
    const out=check(JSON.parse(raw),s);if(!out)throw Error('outside classroom scope');
    return out;
  }
  window.ClassDrawOnline=Object.freeze({generate});
})();
