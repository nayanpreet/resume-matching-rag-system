import os, json, time
import requests
from .ollama import ModelError

class GroqClient:
    cloud = True
    def __init__(self, model='openai/gpt-oss-120b'):
        self.model, self.calls, self.metrics = model, 0, []
        self.key = os.environ.get('GROQ_API_KEY', '')
        if not self.key: raise ModelError('Set GROQ_API_KEY in your terminal first.')
    def check(self):
        return [self.model]  # authentication is checked on the first actual request
    def json_chat(self, system, user, max_tokens=1900):
        start=time.perf_counter()
        payload=dict(model=self.model, messages=[dict(role='system',content=system),dict(role='user',content=user)],response_format={'type':'json_object'},temperature=0,reasoning_effort='low',max_completion_tokens=max_tokens+1200)
        for attempt in range(3):
            self.calls+=1
            try:
                r=requests.post('https://api.groq.com/openai/v1/chat/completions',headers={'Authorization':'Bearer '+self.key},json=payload,timeout=60)
            except requests.RequestException as e: raise ModelError('Groq connection failed; check internet access.') from e
            if r.status_code==429 and attempt<2:
                try: delay=min(60,max(2,float(r.headers.get('retry-after',15))))
                except ValueError: delay=15
                time.sleep(delay); continue
            if not r.ok: raise ModelError(f'Groq HTTP {r.status_code}: {r.text[:300]}')
            try:
                body=r.json(); obj=json.loads(body['choices'][0]['message']['content']); usage=body.get('usage',{})
                if not isinstance(obj,dict): raise ValueError('Expected JSON object')
            except (ValueError,KeyError,IndexError,TypeError) as e: raise ModelError('Groq returned invalid or incomplete JSON.') from e
            self.metrics.append(dict(wall_seconds=round(time.perf_counter()-start,3),prompt_tokens=usage.get('prompt_tokens'),output_tokens=usage.get('completion_tokens')))
            return obj
        raise ModelError('Groq rate limit reached.')
