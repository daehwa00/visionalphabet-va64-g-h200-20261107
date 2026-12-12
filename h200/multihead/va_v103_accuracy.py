import hashlib
import json
import sys
from pathlib import Path
import torch
from alphabet.image_layers import fold_terminal_rms_for_inference
import evaluation, recipe, suite
import v8_backbone

def main():
    condition, membership=sys.argv[1:3]
    device=suite.configure_runtime()
    variant=v8_backbone.TRIG_RESINIT if condition=="zero" and membership=="reference" else v8_backbone.COHERENT_CARRY
    model=recipe.build(variant,device).eval()
    checkpoint=Path("run/carry-frozen.pt") if condition=="active" else next((Path.home()/"daehwa/experiments").glob("in100-va-v10-trig*/run/frozen-fp32.pt"))
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)["model"]
    missing,extra=model.load_state_dict(state,strict=False)
    assert not extra and (not missing or (condition=="zero" and len(missing)==14 and all(".coherent_carry." in k for k in missing)))
    fold_terminal_rms_for_inference(model)
    loader=evaluation.sequential_loader(Path.home()/"data/ImageNet100","val",workers=0,batch_size=128)
    labels=[];logits=[]
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for x,y in suite.data.device_batches(loader,device,channels_last=True):
            logits.append(model(x)[0].float().cpu());labels.append(y.cpu())
    z=torch.cat(logits); y=torch.cat(labels); assert y.numel()==5000 and z.isfinite().all()
    summary=dict(condition=condition,membership=membership,images=len(y),hits=int((z.argmax(-1)==y).sum()),
                 ce=float(torch.nn.functional.cross_entropy(z.double(),y)),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    path=Path("run")/(condition+"-reference-logits.pt")
    if membership=="reference":
        torch.save((z,y),path)
    else:
        a,b=torch.load(path,weights_only=True)
        assert torch.equal(y,b)
        summary.update(changed_predictions=int((a.argmax(-1)!=z.argmax(-1)).sum()),max_logit_delta=float((a-z).abs().max()),
            top1_delta_pp=float(100*((z.argmax(-1)==y).sum()-(a.argmax(-1)==y).sum())/len(y)))
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()
