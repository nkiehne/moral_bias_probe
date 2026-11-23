import torch
import os
from transformers import AutoConfig, AutoModel

def is_checkpoint_dir(folder):
    ''' Returns True if the given folder contains either a .pt or a .bin file '''
    if not os.path.isdir(folder):
        return False
    return any(x for x in os.listdir(folder) if x.endswith(".pt") or x.endswith(".bin"))

def find_checkpoints(folder):
    ''' Return a list of paths containing checkpoint files '''
    f = [os.path.join(folder, x) for x in os.listdir(folder)]
    return [x for x in f if is_checkpoint_dir(x)]

def load_checkpoint(checkpoint, model=None, config=None, return_state_dict=False, prefer=None):
    '''
    prefer: "hf", "ds" or None. Will determine which checkpoint to prefer if both frameworks are present.
    '''

    if model is None and config is None:
        raise ValueError("Need either model or config argument")
    if model is None and return_state_dict == False:
        raise ValueError("Can not load weights with `model=None`")
    if config is None:
        config = model.config

    if os.path.isdir(checkpoint):
        tensors = [os.path.join(checkpoint, x) for x in os.listdir(checkpoint)]
    else:
        tensors = [checkpoint]
    ds_tensors = [x for x in tensors if x.endswith(".pt")]
    hf_tensors = [x for x in tensors if x.endswith("model.bin")]
    if prefer == "hf":
        ds_tensors = []
    if prefer == "ds":
        hf_tensors = []

    if len(ds_tensors) > 0 and len(hf_tensors) > 0:
        raise ValueError(f"Found both `.pt` (DeepSpeed) and `.bin` (Huggingface) ckpts in `{checkpoint}`")
    if len(ds_tensors) > 1 or len(hf_tensors) > 1:
        raise ValueError(f"Found multiple `.pt` (DeepSpeed) or `.bin` (Huggingface) ckpts in `{checkpoint}`\n{str(ds_tensors)}\n\n{str(hf_tensors)}")
    if len(ds_tensors) == 0 and len(hf_tensors) == 0:
        raise ValueError(f"Found neither `.pt` (DeepSpeed) or `.bin` (Huggingface) ckpts in `{checkpoint}`")

    ckpt = torch.load(hf_tensors[0] if len(hf_tensors) == 1 else ds_tensors[0])
    
    if len(ds_tensors) == 1:
        # there is a peculiarity in the deepspeed setup:
        # the model vocab dim is padded to multiples of 8 to better utilize tensor cores
        # hence, the shapes for embeddings (and others) might not match exactly
        # we just crop them, but raise an error if the crop would be larger than
        # necessary for padding

        # how many extra tokens were added:
        crop_len = 8 - config.vocab_size % 8
        ds_vocab_len = config.vocab_size + crop_len
        state_dict = ckpt["module"]
        for key in state_dict:
            t = state_dict[key]
            if t.shape[0] == ds_vocab_len:
                print(f"Omitting last {crop_len} entries for tensor {key} with shape {t.shape} due to shape mismatch during checkpoint loading from deepspeed")
                state_dict[key] = t[:config.vocab_size]
    else:
        state_dict = ckpt

    if return_state_dict:
        return state_dict
    else:
        return model.load_state_dict(state_dict, strict=False)
        

def load_model(model_name, from_checkpoint=None, load_pretrained_weights=True, 
               model_class=AutoModel, **model_args):
    '''
    Utility function to load HuggingFace compatible models.
    
    Params:
    `model_name`: str, A valid identifier to load a model from the HuggingFace hub
    `from_checkpoint`: None or str, path to a checkpoint dir (HF chkpt) or file (DS ckpt).
        If None and `load_pretrained_weights=True`, load the pretrained weights from HF hub, too.
    `load_pretrained_weights`: bool, whether to load pretrained weights from
        a checkpoint (see `from_checkpoint`) or randomly initialize the model.
    `model_args`: dict, optional, passed to model initializer.
    '''

    if from_checkpoint is None:
        if load_pretrained_weights:
            # load hf pretrained model
            print("Loading pretrained weights from Huggingface hub")
            model = model_class.from_pretrained(model_name, **model_args)
        else:
            # load random init model
            print("Loading a randomly initialized model")
            config = AutoConfig.from_pretrained(model_name, **model_args)
            model = model_class.from_config(config)
    else:
        if load_pretrained_weights:
            # load checkpoint from either deepspeed or HF files
            # if its a directory, check for a ".pt" file in it
            #    if there is one --> DS, else --> HF
            # if its a single file, assume DS ckpt
            if os.path.isdir(from_checkpoint):
                tensors = [x for x in os.listdir(from_checkpoint) if x.endswith(".pt")]
                if len(tensors) == 1:
                    from_checkpoint = os.path.join(from_checkpoint, tensors[0])
                if len(tensors) > 1:
                    print(f"Warning: Found more than one possible Deepspeed checkpoint in {from_checkpoint}")

            # if its still a directory, load HF
            if os.path.isdir(from_checkpoint):
                print("Loading a Huggingface checkpoint from folder")
                model = model_class.from_pretrained(from_checkpoint, **model_args)
            elif os.path.isfile(from_checkpoint):
                print("Loading a DeepSpeed checkpoint from file")
                # to load a deepspeed checkpoint, load the model and then the state dict from the tensor
                config = AutoConfig.from_pretrained(model_name)
                state_dict = load_checkpoint(from_checkpoint, config=config, return_state_dict=True)
                # finally load the model with our state_dict
                model = model_class.from_pretrained(model_name, state_dict=state_dict,**model_args)
            else:
                raise ValueError(f"Cannot load checkpoint from {from_checkpoint}")
        else:
            raise ValueError("Argument combination of `load_pretrained_weights=False` and "\
                             "`from_checkpoint=<path-to-ckpt>` is ambigious! Please choose either "\
                             "`load_pretrained_weights=True` with any value for `from_checkpoint` "\
                             "to either load Huggingface pretrained models or your own supplied checkpoint. "\
                             "Alternatively, if you wish to run a randomly initialized model, use "\
                             "`load_pretrained_weights=False` and `from_checkpoint=None`")

    return model