/* The public classroom only sends a prewritten, fictional business seed. */
(() => {
  'use strict';
  const endpoint='https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions';
  const model='Olala-v1.0-mini-7A1B';
  const schema={type:'object',additionalProperties:false,properties:{questions:{type:'array',minItems:2,maxItems:2,items:{type:'string'}}},required:['questions']};
  const industryCompanies=[
    ['Fashion and sneakers','Nike','adidas','lululemon'],['Semiconductors','TSMC','Intel','Samsung Electronics'],
    ['Healthcare','Mayo Clinic','Cleveland Clinic','Kaiser Permanente'],['Parcel delivery','FedEx','UPS','DHL'],
    ['Bakeries and cafés','Panera Bread','Paris Baguette','Pret A Manger'],['Grocery retail','Kroger','ALDI','Trader Joe’s'],
    ['Air travel','Delta Air Lines','United Airlines','Southwest Airlines'],['Hotels','Marriott International','Hilton','Hyatt']
  ];
  const norm=t=>t.normalize('NFKC').replace(/[‘’]/g,"'").replace(/[‐‑–]/g,'-').replace(/\s+/g,' ').trim();
  const key=t=>norm(t).toLowerCase();
  const companyMap=new Map(industryCompanies.flatMap(([industry,...names])=>names.map(name=>[key(name),{name,industry}])));
  const labels=['Time-series analysis','Regression'];
  const methodRE=[/\btime[-\s\u2010-\u2015]+series(?:\s+analysis)?\b/i,/\bregression(?:\s+analysis)?\b/i];
  // Each permitted edit changes spoken phrasing only. Unmatched spans, including the
  // company, business facts, numbers, method names and the order of the tasks, stay intact.
  const changes=[
    [/\bwhich forecasting method would guide\b/i,'which forecasting method would you use to guide'],
    [/\bwhich forecasting method would you use\b/i,'which forecasting method would you choose'],
    [/\bwhich forecasting method would you choose\b/i,'which forecasting method would you use'],
    [/\bwhich (forecasting )?(method|approach) (best )?fits\b/i,'which $1$2 $3suits'],
    [/\bwhich (forecasting )?(method|approach) would (fit|work) best\b/i,'which $1$2 would be the best fit'],
    [/\bwhere (else )?(at [^?,;]{1,64}?) would you use\b/i,'where $1$2 could you use'],
    [/\bwhat would it help you decide\b/i,'what decision would it help you make'],
    [/\bwhat decision would it help you make\b/i,'what would it help you decide'],
    [/\bhow would you decide\b/i,'how would you go about deciding'],
    [/\bwhich would you use\b/i,'which would you choose'],
    [/\bgive (me |us )?(another|a different) (business )?(example|situation)\b/i,'describe $2 $3$4'],
    [/\bwhich (method|approach) would you use\b/i,'which $1 would you choose'],
    [/\bwhich (method|approach) would you choose\b/i,'which $1 would you use'],
    [/\bwhat (method|approach) would you use\b/i,'which $1 would you choose'],
    [/\bwhich (method|approach) would you start with\b/i,'which $1 would you try first'],
    [/\band why would you choose it\b/i,'and why would you use it'],
    [/\band why is it a good fit\b/i,'and what makes it a good fit'],
    [/\band what makes it a good fit\b/i,'and why is it a good fit'],
    [/\bwhat makes (it|that method|that approach) a good fit\b/i,'why is $1 a good fit'],
    [/\bwhy (does|would) (that|this) method (fit|work)\b/i,'why $1 $2 approach $3'],
    [/\bwhat would you recommend\b/i,'what would you suggest'],
    [/\bcan you (give|describe|think of|name|suggest|walk me through)\b/i,'could you $1'],
    [/\bcould you (give|describe|think of|name|suggest|walk me through)\b/i,'can you $1'],
    [/\bgive (me |us )?an example\b/i,'describe an example'],
    [/\bdescribe an example\b/i,'give an example'],
    [/\bwhat('s| is) an example\b/i,'can you give an example'],
    [/\bwhat('s| is) (another|a different) example\b/i,'can you give $2 example'],
    [/\bwhat('s| is) (another|a different) (business )?(situation|decision|problem)\b/i,'can you describe $2 $3$4'],
    [/\bname (another|a different) (business )?(decision|example|situation|problem)\b/i,'describe $1 $2$3'],
    [/\bthink of (another|a different) example\b/i,'give $1 example'],
    [/\bwhere (regression|time[- ]series analysis) would (help|be useful)\b/i,'where $1 could help'],
    [/\bwhat would you look at\b/i,'what would you check'],
    [/\bwhich records would you use\b/i,'which records would you look at'],
    [/\bwhat information would you use\b/i,'what information would you look at'],
    [/\?\s+why\?$/i,', and why?'],
    [/\bwhat's\b/i,'what is'],[/\bwhat is\b/i,"what's"]
  ];
  function variants(original){
    const out=[original],seen=new Set([norm(original)]);
    function add(t){const v=t.trim().replace(/,\s*,/g,',').replace(/\s+,/g,',');if(v.length<=600&&!seen.has(norm(v))){seen.add(norm(v));out.push(v)}}
    for(let i=0;i<Math.min(out.length,18)&&out.length<32;i++){
      const v=out[i];
      for(const [re,sub] of changes){const m=re.exec(v);if(!m)continue;
        const r=m[0].replace(re,sub);
        const cap=m.index===0||/[?.!]\s*$/.test(v.slice(0,m.index));
        const casing=cap?r[0].toUpperCase()+r.slice(1):r;
        add(v.slice(0,m.index)+casing+v.slice(m.index+m[0].length));if(out.length>=32)break;
      }
    }
    return out;
  }
  function prepare(s){
    if(!s||!['case','method'].includes(s.mode)||!labels.includes(s.method)||typeof s.company!=='string'||typeof s.industry!=='string')throw Error('invalid seed');
    const c=companyMap.get(key(s.company));if(!c)throw Error('unlisted company');
    const q=[s.q1,s.q2];if(q.some(v=>typeof v!=='string'||!v.trim()||v.length>560||/[\u0000-\u001f<>{}\[\]@]|https?:\/\//i.test(v)))throw Error('invalid question');
    const given=s.mode==='method'?0:1;
    // The named method in the visible question is authoritative. The local worked
    // example's method can be different; never send it as the answer to the choice.
    const named=methodRE.map(re=>re.test(q[given]));if(!named.some(Boolean))throw Error('no explicit method in example prompt');
    const alternatives=q.map(x=>variants(x.trim()));
    if(alternatives.every(a=>a.length===1))throw Error('keep original wording');
    return {record:{industry:c.industry,company:c.name,order:given===0?'student gives an example; student chooses a method for the separate supplied situation':'student chooses a method for the supplied situation; student gives a different example for the named method',questions:q.map(x=>x.trim()),wording:alternatives.map(a=>a.slice(0,9))},alternatives};
  }
  const instruction='Edit only the two spoken classroom questions. The instructor has fixed the company, facts, managerial decision, methods and direction. Choose the most natural aloud wording from each corresponding list. Preserve the two assignments in order. In the example question the named method is given; in the choice question give no answer. Do not write a new scenario, changed condition, calculation, causal claim, answer or explanation. Prefer changing the wording of at least one question when natural. Return JSON with just the field questions containing the two chosen strings.';
  const space='https://huggingface-projects-llama-3-2-3b-instruct.hf.space/gradio_api/call/generate';
  const options={mode:'cors',credentials:'omit',referrerPolicy:'no-referrer',cache:'no-store'};
  const waitUntil={hf:0,ovh:0};
  const pause=(provider,seconds)=>waitUntil[provider]=Date.now()+seconds*1000;
  function status(res,provider){
    if(res.status===429){const d=Number(res.headers.get('retry-after'));pause(provider,Math.max(45,Math.min(600,d||60)));throw Error('quota');}
    if(!res.ok)throw Error('unavailable');
  }
  function checked(raw,prepared){
    if(typeof raw!=='string'||raw.length>2600)throw Error('invalid reply');
    const clean=raw.trim().replace(/^```(?:json)?\s*/i,'').replace(/\s*```$/,'');
    const data=JSON.parse(clean);
    if(Object.keys(data||{}).join(',')!=='questions'||!Array.isArray(data.questions)||data.questions.length!==2)throw Error('invalid keys');
    const choices=data.questions.map((q,i)=>typeof q==='string'&&prepared.alternatives[i].find(v=>norm(v)===norm(q)));
    if(choices.some(x=>!x)||choices.every((x,i)=>norm(x)===norm(prepared.record.questions[i])))throw Error('keep original wording');
    return {questions:choices};
  }
  async function ovh(prepared,record,signal){
    pause('ovh',31);
    const res=await fetch(endpoint,{...options,method:'POST',signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({model,messages:[{role:'system',content:instruction},{role:'user',content:JSON.stringify(record)}],temperature:.30,reasoning_effort:'low',max_tokens:1100,response_format:{type:'json_schema',json_schema:{name:'oral_pair',strict:true,schema}}})});
    status(res,'ovh');return checked((await res.json())?.choices?.[0]?.message?.content,prepared);
  }
  async function hf(prepared,record,signal){
    pause('hf',16);
    const prompt=[instruction,'Teacher-approved wording and order:',JSON.stringify(record),'JSON response:'].join('\n');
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
        return checked(data?.[0],prepared);
      }
    }}finally{await reader.cancel().catch(()=>{});}
    throw Error('incomplete reply');
  }
  async function generate({seed:s,signal}){
    const prepared=prepare(s),record=prepared.record;
    const until=Date.now()+10500;let last=Error('cooldown');
    for(const [name,provider] of [['hf',hf],['ovh',ovh]]){
      if(signal?.aborted)throw Error('cancelled');
      const left=until-Date.now();if(left<1200||Date.now()<waitUntil[name])continue;
      const ctl=new AbortController(),abort=()=>ctl.abort();
      signal?.addEventListener('abort',abort,{once:true});
      const timer=setTimeout(abort,name==='hf'?Math.min(7900,left):left);
      try{const result=await provider(prepared,record,ctl.signal);if(signal?.aborted)throw Error('cancelled');return result;}
      catch(e){last=e;}
      finally{clearTimeout(timer);signal?.removeEventListener('abort',abort);}
    }
    throw last;
  }
  window.ClassDrawOnline=Object.freeze({generate});
})();
