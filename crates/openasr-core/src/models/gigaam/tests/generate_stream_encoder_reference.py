"""Capture all official layer caches and outputs for bounded audio chunks.

Usage: python generate_stream_encoder_reference.py MODEL_DIR AUDIO OUT_DIR
Run with trusted frozen source in the isolated official baseline environment.
"""
import argparse
import importlib.util
import json
import socket
import sys
import types
from pathlib import Path
import torch
import torchaudio


def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("audio",type=Path);p.add_argument("output",type=Path);p.add_argument("--feature-frames",type=int);args=p.parse_args()
    class NoNetwork(socket.socket):
        def connect(self,*a,**k):raise RuntimeError("network disabled")
        def connect_ex(self,*a,**k):raise RuntimeError("network disabled")
    socket.socket=NoNetwork;torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location("audited_gigaam",args.source/"modeling_gigaam.py");module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    model=module.GigaAMModel.from_pretrained(str(args.source),local_files_only=True,use_safetensors=True,device="cpu").eval();encoder=model.model.encoder
    audio,rate=torchaudio.load(args.audio)
    if rate!=16000 or audio.shape[0]!=1:raise ValueError("expected mono 16 kHz")
    lookup={id(layer):(s,i) for s,stack in enumerate(encoder.encoder.encoders) for i,layer in enumerate(stack.layers)}
    original=encoder._stream_layer
    with torch.inference_mode():
        features,length=model.model.preprocessor(audio,torch.tensor([audio.shape[1]]))
        if args.feature_frames is not None:
            if not 0 < args.feature_frames <= features.shape[-1]:raise ValueError("invalid feature frame limit")
            features=features[:,:,:args.feature_frames].contiguous();length=torch.tensor([args.feature_frames])
        for ms in (160,320,640):
            chunk=ms//40;size=chunk*4;state=encoder.create_stream_state(chunk,32);root=args.output/str(ms);root.mkdir(parents=True,exist_ok=True);steps=[];active={}
            def save(name,tensor):
                data=tensor.detach().contiguous().numpy().astype("<f4",copy=False).tobytes();active["fields"][name]=[len(active["buffer"])//4,len(data)//4];active["buffer"].extend(data)
            def capture(_self,layer,x,cache,state,ds,valid,geometry=None):
                out=original(layer,x,cache,state,ds,valid,geometry);s,i=lookup[id(layer)];prefix=f"layer-{s}-{i}"
                save(prefix+"-output",out);save(prefix+"-query",cache.query);save(prefix+"-value",cache.value)
                if cache.has_convolution:save(prefix+"-mean",cache.mean);save(prefix+"-conv",cache.convolution.transpose(1,2))
                return out
            encoder._stream_layer=types.MethodType(capture,encoder)
            handle=encoder.frontend.register_forward_hook(lambda _m,_i,out:save("embeddings",out[0]))
            for index,start in enumerate(range(0,int(length[0]),size)):
                count=min(size,int(length[0])-start);active={"index":index,"position":state.position,"valid_input":count,"fields":{},"buffer":bytearray()}
                encoded,valid,_=encoder(features[:,:,start:start+count],torch.tensor([count]),state=state,final=start+count==int(length[0]));save("encoded",encoded.transpose(1,2));active["valid_output"]=int(valid[0])
                (root/f"{index:04d}.f32").write_bytes(active.pop("buffer"));steps.append(active)
            handle.remove();encoder._stream_layer=original
            (root/"shape.json").write_text(json.dumps({"chunk":chunk,"steps":steps})+"\n")


if __name__ == "__main__":main()
