import argparse, urllib.request,time,json,base64,io
from pathlib import Path
from contextlib import nullcontext
from PIL import Image
parser=argparse.ArgumentParser(description="NemoChonk live vision SSE/disk-prefix regression (single-session disk-only server).")
parser.add_argument("image",type=Path,help="A non-symmetric image.")
parser.add_argument("--url",default="http://127.0.0.1:8080/v1/chat/completions")
parser.add_argument("--model",default="NemoChonk-Nano")
parser.add_argument("--side",type=int,default=0,help="Optionally reduce longest edge for a faster regression.")
parser.add_argument("--events",type=Path,help="Optional path for raw JSONL SSE events (overwritten).")
args=parser.parse_args()
url=args.url
source=Image.open(args.image).convert('RGB')
if args.side>0:source.thumbnail((args.side,args.side))
original=io.BytesIO();source.save(original,format='WEBP',lossless=True);image=original.getvalue()
other=io.BytesIO()
# Alter the pixels while retaining the exact dimensions and placeholder count.
source.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(other,format='WEBP',lossless=True)
if other.getvalue()==image:raise ValueError('use a non-symmetric test image')
marker='nemo-vision-cache-proof-'+str(time.time_ns())
def request(name, image, question):
 content=[{'type':'text','text':marker+'\n' if image else 'Unrelated prompt '+str(time.time_ns())}]
 if image:
  content.append({'type':'image_url','image_url':{'url':'data:image/webp;base64,'+base64.b64encode(image).decode()}})
 content.append({'type':'text','text':question})
 body={'model':args.model,'stream':True,'return_progress':True,'cache_prompt':True,'cache_persist':True,'reasoning_effort':'minimal','max_tokens':8,'temperature':0,'messages':[{'role':'user','content':content}]}
 start=time.monotonic();stages=set();progress=[];cache=0;source='none';last=None
 print('START',name,flush=True)
 with urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=600) as response, (args.events.open('a') if args.events else nullcontext(None)) as log:
  print('HTTP',name,response.status,'at',round(time.monotonic()-start,2),flush=True)
  for line in response:
   if not line.startswith(b'data: '):continue
   raw=line[6:].strip()
   if raw==b'[DONE]':break
   event=json.loads(raw);now=round(time.monotonic()-start,3)
   if log:log.write(json.dumps({'name':name,'elapsed':now,'event':event})+'\n');log.flush()
   if event.get('error'):raise RuntimeError(event['error'])
   p=event.get('prompt_progress')
   if not p:continue
   stage=p.get('stage','prefill');done=p.get('stage_completed');total=p.get('stage_total')
   stages.add(stage);cache=max(cache,p.get('cache',0))
   if p.get('cache_source')=='disk':source='disk'
   if stage=='prefill':
    if not progress or progress[-1]!=p.get('processed'):progress.append(p.get('processed'));print(name,now,'pp',p.get('processed'),p.get('total'),'cache',p.get('cache'),p.get('cache_source'),flush=True)
   elif stage!=last or stage in ('vision_workspace','vision_patch','vision_encode','vision_project','vision_unload') or done==total:
    print(name,now,stage,done,total,flush=True)
   last=stage
 print('RESULT',name,round(time.monotonic()-start,2),'cache',cache,source,'stages',sorted(stages),'pp',progress,flush=True)
 return stages,cache,source,progress
if args.events:args.events.write_text('')
a=request('original',image,'Describe the wings.'+' context'*2200)
assert 'vision_encode' in a[0] and len(a[3])>=3,a
request('evict',None,'Say OK.')
b=request('same-image-different-tail',image,'What color is the halo?')
assert b[2]=='disk' and b[1]>0 and 'vision_encode' not in b[0],b
c=request('changed-image-same-grid',other.getvalue(),'Describe the wings.')
assert 'vision_encode' in c[0] and c[1]<b[1],(b,c)
print('PASS: intermediate text prefill, disk reuse of image with changed tail, same-grid image invalidation',flush=True)
