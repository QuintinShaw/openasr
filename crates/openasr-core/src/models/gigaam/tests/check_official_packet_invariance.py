"""Compare official encoder outputs across log-mel packet boundaries.

Usage: python check_official_packet_invariance.py MODEL_DIR AUDIO
Run only in the audited local environment with trusted official source.
"""
import argparse
import importlib.util
import socket
import sys
from pathlib import Path
import torch
import torchaudio


def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("audio",type=Path);p.add_argument("--rebuild-rope",action="store_true");args=p.parse_args()
    class NoNetwork(socket.socket):
        def connect(self,*a,**k):raise RuntimeError("network disabled")
        def connect_ex(self,*a,**k):raise RuntimeError("network disabled")
    socket.socket=NoNetwork;torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location("audited_gigaam",args.source/"modeling_gigaam.py");module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    model=module.GigaAMModel.from_pretrained(str(args.source),local_files_only=True,use_safetensors=True,device="cpu").eval();encoder=model.model.encoder
    if args.rebuild_rope:
        with torch.no_grad():
            for table in encoder.encoder.rope_bank.tables.values():
                dim=table.cos.shape[-1]*2
                inverse=1.0 / 10000.0 ** (torch.arange(0,dim,2,dtype=torch.float32)/dim)
                positions=torch.arange(table.cos.shape[-2],dtype=torch.float32)
                freq=torch.outer(positions,inverse)
                table.cos.copy_(freq.cos()[None,None]);table.sin.copy_(freq.sin()[None,None])
    audio,rate=torchaudio.load(args.audio)
    if rate!=16000 or audio.shape[0]!=1:raise ValueError("expected mono 16 kHz")
    with torch.inference_mode():
        features,length=model.model.preprocessor(audio,torch.tensor([audio.shape[1]]));total=int(length[0])
        for ms in (160,320,640):
            chunk=ms//40;size=chunk*4
            def run(pattern):
                state=encoder.create_stream_state(chunk,32);outputs=[];at=0;index=0
                while at<total:
                    end=min(total,at+pattern[index%len(pattern)]);final=end==total
                    encoded,_,state=encoder(features[:,:,at:end],torch.tensor([end-at]),state=state,final=final)
                    outputs.append(encoded);at=end;index+=1
                return torch.cat(outputs,dim=-1)
            one=run([size]);whole=run([total]);irregular=run([1,7,3,19,2,31,5])
            if one.shape!=whole.shape or one.shape!=irregular.shape:raise AssertionError("shape differs")
            print(f"context_ms={ms} output_frames={one.shape[-1]} max_abs_whole={(one-whole).abs().max().item()} max_abs_irregular={(one-irregular).abs().max().item()}",flush=True)


if __name__ == "__main__":main()
