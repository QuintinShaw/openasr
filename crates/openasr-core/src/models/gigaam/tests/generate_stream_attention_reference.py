"""Capture official streamed attention inputs, masks and outputs on real audio.

Usage: python generate_stream_attention_reference.py MODEL_DIR AUDIO OUT_DIR
Trusted frozen official source and the isolated baseline environment required.
"""
import argparse
import importlib.util
import json
import socket
import sys
from pathlib import Path
import torch
import torchaudio


def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("audio",type=Path);p.add_argument("output",type=Path);args=p.parse_args()
    class NoNetwork(socket.socket):
        def connect(self,*args,**kwargs): raise RuntimeError("network disabled")
        def connect_ex(self,*args,**kwargs): raise RuntimeError("network disabled")
    socket.socket=NoNetwork
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location("audited_gigaam",args.source/"modeling_gigaam.py");module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    model=module.GigaAMModel.from_pretrained(str(args.source),local_files_only=True,use_safetensors=True,device="cpu").eval()
    audio,rate=torchaudio.load(args.audio)
    if rate!=16000 or audio.shape[0]!=1: raise ValueError("expected mono 16 kHz")
    encoder=model.model.encoder
    with torch.inference_mode():
        features,length=model.model.preprocessor(audio,torch.tensor([audio.shape[1]]))
        for ms in (160,320,640):
            chunk=ms//40; size=chunk*4; state=encoder.create_stream_state(chunk,32); root=args.output/str(ms);root.mkdir(parents=True,exist_ok=True);metadata=[];active={}
            def save(name,value): (root/f"{name}.f32").write_bytes(value.detach().contiguous().numpy().astype("<f4",copy=False).tobytes())
            handles=[]
            for stack,layer_index in [(0,0),(1,0),(2,0)]:
                def capture(_mod,inputs,kwargs,output,stack=stack):
                    q,v,_,_,mask=inputs;past=kwargs["offset"];current=q.shape[1]-past
                    label=f"{active['index']:04d}-stack-{stack}"
                    save(f"{label}-q",q);save(f"{label}-v",v);save(f"{label}-mask",torch.where(mask,torch.tensor(float('-inf')),torch.tensor(0.0)));save(f"{label}-output",output)
                    active["stacks"][str(stack)]={"past":past,"current":current,"history":q.shape[1],"channels":q.shape[2]}
                handles.append(encoder.encoder.encoders[stack].layers[layer_index].self_attn.register_forward_hook(capture,with_kwargs=True))
            for index,start in enumerate(range(0,int(length[0]),size)):
                count=min(size,int(length[0])-start);active={"index":index,"position":state.position,"valid":(count+3)//4,"stacks":{}}
                final=start+count==int(length[0]);encoder(features[:,:,start:start+count],torch.tensor([count]),state=state,final=final)
                metadata.append(active)
            for handle in handles:handle.remove()
            (root/"shape.json").write_text(json.dumps({"chunk":chunk,"steps":metadata})+"\n")


if __name__ == "__main__":main()
