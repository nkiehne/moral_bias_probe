import logging
import time
from typing import Callable, Dict
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from tensorrt import ICudaEngine
from tensorrt.tensorrt import Logger, Runtime
from transformers import AutoTokenizer, BatchEncoding, GPT2LMHeadModel, AutoModelForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions
from transformer_deploy.utils.generative_model import GPTModelWrapper
import inspect
from transformers import TensorType

from transformer_deploy.backends.ort_utils import create_model_for_provider, inference_onnx_binding, optimize_onnx
from transformer_deploy.backends.pytorch_utils import convert_to_onnx, get_model_size
from transformer_deploy.backends.trt_utils import build_engine, load_engine, save_engine

import os

def hf_to_onnx(model, onnx_path, output_names, tokenizer, var_output_seq=True,):
    input_ids = tokenizer("Here is some text to encode Hello World", add_special_tokens=True, return_attention_mask=False, return_tensors="pt")
    # some inference engines don't support int64 tensor as inputs, we convert all input tensors to int32 type
    for k, v in input_ids.items():  # type: str, torch.Tensor
        input_ids[k] = v.type(dtype=torch.int32)
    
    convert_to_onnx(
        model_pytorch=model,
        output_path=onnx_path,
        inputs_pytorch=dict(input_ids),
        quantization=False,
        var_output_seq=var_output_seq, 
        output_names=output_names,
    )

def hf_to_trt(model, output_names, tokenizer, folder="", plan_name=None, fp16=False, var_output_seq=True,
             runtime=None, min_shape=None, opt_shape=None, max_shape=None, workspace_size=44 * 1000**3, force=False):
    model_dir = os.path.join(folder, model.name_or_path)
    onnx_path = os.path.join(model_dir, "model.onnx")
    # make sure model dir exists
    os.makedirs(model_dir, exist_ok=True)

    trt_model_name = plan_name
    if trt_model_name is None:
        trt_model_name = os.path.join(model_dir, f"model_{'fp16' if fp16 else 'fp32'}.plan")

    # is it there already?
    if not force and os.path.exists(trt_model_name):
        return

    # first convert to onnx if necessary
    if force or not os.path.exists(onnx_path):
        hf_to_onnx(model, onnx_path, output_names, tokenizer, var_output_seq)
    model.eval()

    if runtime is None:
        trt_logger: Logger = trt.Logger(trt.Logger.INFO)
        runtime: Runtime = trt.Runtime(trt_logger)
    else:
        trt_logger = runtime.logger

    if min_shape is None:
        min_shape = (1,1)
    
    if opt_shape is None:
        opt_shape = (1,tokenizer.model_max_length//2)

    if max_shape is None:
        max_shape = (1, tokenizer.model_max_length)

    engine: ICudaEngine = build_engine(
        runtime=runtime,
        onnx_file_path=onnx_path,
        logger=trt_logger,
        min_shape=min_shape,
        optimal_shape=opt_shape,
        max_shape=max_shape,
        workspace_size= workspace_size,
        fp16=fp16,
        int8=False,
    )
    save_engine(engine, trt_model_name)
    del engine