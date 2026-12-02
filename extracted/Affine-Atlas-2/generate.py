import argparse
import torch
from model import LM,BOS,EOS,encode,decode

def load(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=LM(**ck['config']).to(device)
    model.load_state_dict(ck['model'])
    return model.eval()

@torch.inference_mode()
def generate_ids(model,prompt,limit,temperature,seed):
    device=next(model.parameters()).device
    generator=torch.Generator(device=device).manual_seed(seed)
    state={}
    for token in [BOS,*encode(prompt)]:
        logits=model(torch.tensor([[token]],device=device),state)[0,0]
    output=[]
    for _ in range(limit):
        logits[BOS]=-torch.inf
        idx=(torch.multinomial((logits/max(temperature,1e-8)).softmax(-1),1,generator=generator)
             if temperature>0 else logits.argmax().view(1))
        if idx.item()==EOS: break
        output.append(idx.item())
        logits=model(idx.view(1,1),state)[0,0]
    return output

def generate(model,prompt,limit,temperature,seed):
    return decode(generate_ids(model,prompt,limit,temperature,seed))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',default='weights/affine-atlas-2-final.pt')
    p.add_argument('--prompt',default='The function ')
    p.add_argument('--tokens',type=int,default=128)
    p.add_argument('--temperature',type=float,default=0.8)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    torch.set_num_threads(1)
    print(a.prompt+generate(load(a.weights,a.device),a.prompt,a.tokens,a.temperature,a.seed))
