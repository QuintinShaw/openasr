"""Capture official streamed convolution inputs, outputs and bounded caches.

Usage: python generate_stream_convolution_reference.py MODEL_DIR AUDIO OUT_DIR
Trusted frozen official source and isolated baseline environment required.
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
    if rate!=16000 or audio.shape[0]!=1:raise ValueError("expected mono 16 kHz")
    encoder=model.model.encoder
    with torch.inference_mode():
        features,length=model.model.preprocessor(audio,torch.tensor([audio.shape[1]]))
        for ms in (160,320,640):
            chunk=ms//40;size=chunk*4;state=encoder.create_stream_state(chunk,32);root=args.output/str(ms);root.mkdir(parents=True,exist_ok=True);metadata=[];active={}
            def save(name,value): (root/f"{name}.f32").write_bytes(value.detach().contiguous().numpy().astype("<f4",copy=False).tobytes())
            handles=[]
            for stack in (0,2):
                def before(_module,inputs,stack=stack):
                    x,valid,context,cache,*_=inputs;label=f"{active['index']:04d}-stack-{stack}";past=context.shape[-1]-x.shape[1]
                    save(f"{label}-input",x);save(f"{label}-context",context.float())
                    if cache.mean is not None:save(f"{label}-past-mean",cache.mean)
                    old=cache.convolution if cache.convolution is not None else x.new_zeros(1,x.shape[-1],2)
                    save(f"{label}-past-conv",old.transpose(1,2))
                    active["stacks"][str(stack)]={"past":past,"current":x.shape[1],"history":context.shape[-1],"channels":x.shape[-1],"valid":int(valid.sum())}
                def after(_module,inputs,output,stack=stack):
                    cache=inputs[3];label=f"{active['index']:04d}-stack-{stack}"
                    save(f"{label}-output",output);save(f"{label}-next-mean",cache.mean);save(f"{label}-next-conv",cache.convolution.transpose(1,2))
                layer=encoder.encoder.encoders[stack].layers[0].conv_module
                handles.append(layer.register_forward_pre_hook(before));handles.append(layer.register_forward_hook(after))
            for index,start in enumerate(range(0,int(length[0]),size)):
                count=min(size,int(length[0])-start);active={"index":index,"position":state.position,"stacks":{}}
                encoder(features[:,:,start:start+count],torch.tensor([count]),state=state,final=start+count==int(length[0]));metadata.append(active)
            for handle in handles:handle.remove()
            (root/"shape.json").write_text(json.dumps({"chunk":chunk,"steps":metadata})+"\n")


if __name__ == "__main__":main()
