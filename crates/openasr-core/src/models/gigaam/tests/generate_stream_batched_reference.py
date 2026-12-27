"""Capture official per-call ready batches across real-audio packet schedules.

Usage: python generate_stream_batched_reference.py MODEL_DIR AUDIO OUT_DIR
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
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("audio",type=Path);p.add_argument("output",type=Path);args=p.parse_args()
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
        features,length=model.model.preprocessor(audio,torch.tensor([audio.shape[1]]));total=int(length[0])
        for ms in (160,320,640):
            chunk=ms//40;size=chunk*4
            for schedule,pattern in (("whole",[total]),("irregular",[1,7,3,19,2,31,5]),("multi",[size*2+3,size*3-1,5])):
                state=encoder.create_stream_state(chunk,32);root=args.output/str(ms)/schedule;root.mkdir(parents=True,exist_ok=True);steps=[];packets=[];active={}
                (root/"logmel.f32").write_bytes(features.transpose(1,2).contiguous().numpy().astype("<f4",copy=False).tobytes())
                def save(name,tensor):
                    data=tensor.detach().contiguous().numpy().astype("<f4",copy=False).tobytes();active["fields"][name]=[len(active["buffer"])//4,len(data)//4];active["buffer"].extend(data)
                def capture(_self,layer,x,cache,state,ds,valid,geometry=None):
                    out=original(layer,x,cache,state,ds,valid,geometry);s,i=lookup[id(layer)];prefix=f"layer-{s}-{i}"
                    save(prefix+"-output",out);save(prefix+"-query",cache.query);save(prefix+"-value",cache.value)
                    if cache.has_convolution:save(prefix+"-mean",cache.mean);save(prefix+"-conv",cache.convolution.transpose(1,2))
                    return out
                encoder._stream_layer=types.MethodType(capture,encoder)
                handle=encoder.frontend.register_forward_hook(lambda _m,_i,out:save("embeddings",out[0]))
                at=0;packet_index=0
                while at<total:
                    end=min(total,at+pattern[packet_index%len(pattern)]);count=end-at;final=end==total
                    pending=0 if state.pending is None else state.pending.shape[2]
                    ready=pending+count if final else (pending+count)//size*size
                    active={"index":len(steps),"position":state.position,"valid_input":ready,"batch_input":((ready+size-1)//size)*size,"fields":{},"buffer":bytearray()}
                    encoded,valid,_=encoder(features[:,:,at:end],torch.tensor([count]),state=state,final=final)
                    packets.append({"frames":count,"final":final})
                    if ready:
                        save("encoded",encoded.transpose(1,2));active["valid_output"]=int(valid[0])
                        for i,cache in enumerate(state.frontend):save(f"frontend-{i}",cache)
                        (root/f"{len(steps):04d}.f32").write_bytes(active.pop("buffer"));steps.append(active)
                    else:
                        assert not active["fields"] and encoded.shape[-1]==0
                    at=end;packet_index+=1
                handle.remove();encoder._stream_layer=original
                (root/"shape.json").write_text(json.dumps({"chunk":chunk,"packets":packets,"steps":steps})+"\n")


if __name__ == "__main__":main()
