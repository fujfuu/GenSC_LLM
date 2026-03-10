'''
加入mask_ratio來限制一個batch時最大mask的比例，優先mask信心值低的token
加入mask時有不連續掩蔽(Discontinuous masking)的效果
'''

import os
import gc
import re
import math
import pickle as pkl
import time
import json
from random import *
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from typing import Tuple, Any
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn, Tensor, device
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from w3lib.html import remove_tags
from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer, util

from unsloth import FastLanguageModel
from transformers import AutoTokenizer

try:
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
except AttributeError:
    pass

VOCAB_PATH = './dataset/vocab.json'  # 預設路徑
if os.path.exists(VOCAB_PATH):
    print(f"Loading vocab from {VOCAB_PATH} ...")
    vocab = json.load(open(VOCAB_PATH, 'r'))
else:
    print(f"⚠️ Warning: {VOCAB_PATH} not found! KeyBERT mask protection might fail.")
    vocab = {}

class Config():
    snr_noise_list=[0,3,6,9,12,15,18]

    in_features=16
    d_model=128
    vocab_size=None
    max_position_embeddings=128

    num_layers=3
    ffn_dim=512
    attention_heads=8
    activation_function="gelu"
    
    dropout=0.1
    attention_dropout=0.1
    activation_dropout=0.1
    scale_embedding=False                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               
    bos_token_id=None
    pad_token_id=None
    eos_token_id=None
    msk_token_id=4  
    snr_thresholds = {
        0:  0.5,
        3:  0.6,
        6:  0.5,
        9:  0.5,
        12: 0.5,
        15: 0.5,
        18: 0.5
    }
    mask_ratio = 0.5

def _expand_mask(mask, dtype, tgt_len = None):
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len
    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
    inverted_mask = 1.0 - expanded_mask
    return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)

def _make_causal_mask(input_ids_shape, dtype, past_key_values_length = 0):

    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), torch.tensor(torch.finfo(dtype).min))
    mask_cond = torch.arange(mask.size(-1))
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype), mask], dim=-1)
    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


class LearnedPositionalEmbedding(nn.Embedding):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings + 2, embedding_dim)
        self.offset = 2

    def forward(self, input_ids: torch.Tensor, past_key_values_length: int = 0):
        bsz, seq_len = input_ids.shape[:2]
        positions = torch.arange(
            past_key_values_length, past_key_values_length + seq_len, device=self.weight.device
        ).expand(bsz, -1) + self.offset
        return super().forward(positions)

class Attention(nn.Module):
    def __init__(self,  embed_dim,  num_heads, dropout = 0.1, is_decoder=False, bias=True):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.is_decoder = is_decoder
        
        if (self.head_dim * num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {num_heads})."
            )

        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)


        
    def _shape(self, tensor, seq_len, bsz):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, hidden_states, key_value_states=None, past_key_value=None,
                attention_mask=None):

        is_cross_attention = key_value_states is not None

        bsz, tgt_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states) * self.scaling
        
        if (
            is_cross_attention
            and past_key_value is not None
            and past_key_value[0].shape[2] == key_value_states.shape[1]
        ):
            key_states = past_key_value[0]
            value_states = past_key_value[1]
        elif is_cross_attention:
            key_states = self._shape(self.k_proj(key_value_states), -1, bsz)
            value_states = self._shape(self.v_proj(key_value_states), -1, bsz)
        elif past_key_value is not None:
            key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
            value_states = self._shape(self.v_proj(hidden_states), -1, bsz)
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        else:
            
            key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
            value_states = self._shape(self.v_proj(hidden_states), -1, bsz)

        if self.is_decoder:
        
            past_key_value = (key_states, value_states)

        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        
        key_states = key_states.reshape(*proj_shape)
        value_states = value_states.reshape(*proj_shape)


        src_len = key_states.size(1)
        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))
        if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz * self.num_heads, tgt_len, src_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, tgt_len, src_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) + attention_mask
            
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)
            

        attn_weights = nn.functional.softmax(attn_weights, dim=-1)

        attn_probs = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)

        attn_output = torch.bmm(attn_probs, value_states)

        if attn_output.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz * self.num_heads, tgt_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)

        attn_output = self.out_proj(attn_output)


        return attn_output, past_key_value
    
class EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.embed_dim = config.d_model        
        self.self_attn = Attention(
            embed_dim=self.embed_dim,
            num_heads=config.attention_heads,
            dropout=config.attention_dropout,
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = F.gelu
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.ffn_dim)
        self.fc2 = nn.Linear(config.ffn_dim, self.embed_dim)        
        self.input_layer_norm = nn.LayerNorm(self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(self, hidden_states, attention_mask):

        residual = hidden_states  
        hidden_states, _  = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )
        
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        
        hidden_states = residual + hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)

        residual = hidden_states
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = nn.functional.dropout(hidden_states, p=self.activation_dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        hidden_states = self.final_layer_norm(hidden_states)

        clamp_value = torch.finfo(hidden_states.dtype).max - 1000
        hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value) if hidden_states.dtype == torch.float16 and (
            torch.isinf(hidden_states).any() or torch.isnan(hidden_states).any()
        ) else hidden_states

        outputs = (hidden_states,)

        return outputs

class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.d_model

        self.self_attn = Attention(self.embed_dim, config.attention_heads, dropout=config.attention_dropout, is_decoder=True)
        self.encoder_attn = Attention(self.embed_dim, config.attention_heads, dropout=config.attention_dropout, is_decoder=True)
        self.fc1 = nn.Linear(self.embed_dim, config.ffn_dim)
        self.fc2 = nn.Linear(config.ffn_dim, self.embed_dim)
        self.input_layer_norm = nn.LayerNorm(self.embed_dim)
        self.encoder_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim) 
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = F.gelu
        self.activation_dropout = config.activation_dropout   

    def forward(self, 
        hidden_states, 
        attention_mask=None, 
        encoder_hidden_states=None, 
        encoder_attention_mask=None, 
        past_key_value=None,
        ):
    
        residual = hidden_states       

        self_attn_past_key_value = past_key_value[:2] if past_key_value is not None else None
        hidden_states, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            past_key_value=self_attn_past_key_value,
            attention_mask=attention_mask
        )
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)

        cross_attn_present_key_value = None

        if encoder_hidden_states is not None:
            residual = hidden_states            

            cross_attn_past_key_value = past_key_value[-2:] if past_key_value is not None else None
            hidden_states, cross_attn_present_key_value = self.encoder_attn(
                hidden_states=hidden_states,
                key_value_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                past_key_value=cross_attn_past_key_value,
            )
            hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
            hidden_states = residual + hidden_states
            hidden_states = self.encoder_attn_layer_norm(hidden_states)

            present_key_value = present_key_value + cross_attn_present_key_value

        residual = hidden_states
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = nn.functional.dropout(hidden_states, p=self.activation_dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        hidden_states = self.final_layer_norm(hidden_states)

        outputs = (hidden_states,)

        return outputs
    
class Encoder(nn.Module):
    def __init__(self, config, embed_tokens = None):
        super(Encoder, self).__init__()
        self.dropout = config.dropout
        self.padding_idx = config.pad_token_id
        self.max_source_positions = config.max_position_embeddings
        self.embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model, self.padding_idx)
        if embed_tokens is not None:
            self.embed_tokens.weight = embed_tokens.weight
        self.learn_embed_positions = LearnedPositionalEmbedding(config.max_position_embeddings, config.d_model)
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.num_layers)])
        self.layernorm_embedding = nn.LayerNorm(config.d_model)
        

    def forward(self, input_ids, attention_mask,  head_mask=None, inputs_embeds=None):
        
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input = input_ids
            input_ids = input_ids.view(-1, input_ids.shape[-1])
        elif inputs_embeds is not None:
            input = inputs_embeds[:, :, -1]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids) * self.embed_scale


        learning = self.learn_embed_positions(input).to(inputs_embeds.device)      
           
        hidden_states = inputs_embeds + learning 
        hidden_states = self.layernorm_embedding(hidden_states)

        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        if attention_mask is not None:
            attention_mask = _expand_mask(attention_mask, inputs_embeds.dtype)

        if head_mask is not None:
            if head_mask.size()[0] != (len(self.layers)):
                raise ValueError(
                    f"The head_mask should be specified for {len(self.layers)} layers, but it is for"
                    f" {head_mask.size()[0]}."
                )

        for idx, encoder_layer in enumerate(self.layers):
            layer_outputs = encoder_layer(
                        hidden_states,
                        attention_mask,
                    )

            hidden_states = layer_outputs[0]


        return hidden_states
              

class Decoder(nn.Module):
    def __init__(self, config, embed_tokens=None):
        super(Decoder, self).__init__()
        self.config = config
        self.dropout = config.dropout
        self.padding_idx = config.pad_token_id
        self.max_target_positions = config.max_position_embeddings
        self.embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model, self.padding_idx)
        if embed_tokens is not None:
            self.embed_tokens.weight = embed_tokens.weight
        self.learn_embed_positions = LearnedPositionalEmbedding(config.max_position_embeddings, config.d_model)
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_layers)])
        self.layernorm_embedding = nn.LayerNorm(config.d_model)

    def _prepare_decoder_attention_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length):
        combined_attention_mask = None
        if input_shape[-1] > 1:
            combined_attention_mask = _make_causal_mask(
                input_shape, inputs_embeds.dtype, past_key_values_length=past_key_values_length
            ).to(inputs_embeds.device)

        if attention_mask is not None:
            expanded_attn_mask = _expand_mask(attention_mask, inputs_embeds.dtype, tgt_len=input_shape[-1]).to(
                inputs_embeds.device
            )
            combined_attention_mask = (
                expanded_attn_mask if combined_attention_mask is None else expanded_attn_mask + combined_attention_mask
            )

        return combined_attention_mask
    
    def forward(self, 
        input_ids=None,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_values = None,
        inputs_embeds = None):
 
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            inpt = input_ids
            input_shape = inpt.shape
            input_ids = input_ids.view(-1, input_shape[-1])
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
            inpt = inputs_embeds[:, :, -1]
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(inpt) * self.embed_scale

        attention_mask = self._prepare_decoder_attention_mask(
            attention_mask, input_shape, inputs_embeds, past_key_values_length
        )

        if encoder_hidden_states is not None and encoder_attention_mask is not None:
            encoder_attention_mask = _expand_mask(encoder_attention_mask, inputs_embeds.dtype, tgt_len=input_shape[-1])

        learning = self.learn_embed_positions(inpt, past_key_values_length).to(inputs_embeds.device)

        hidden_states = inputs_embeds + learning
        hidden_states = self.layernorm_embedding(hidden_states)

        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        for idx, decoder_layer in enumerate(self.layers):
            
            past_key_value = past_key_values[idx] if past_key_values is not None else None

            layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    past_key_value=past_key_value,
                )
            hidden_states = layer_outputs[0]  
       
        return hidden_states


class LoadDataset(Dataset):
    def __init__(self, name='train'):
        
        with open(args.data_path + '{}_data.pkl'.format(name), 'rb') as f:
            self.data = pkl.load(f)

    def __getitem__(self, index):
        sents = self.data[index]
        return  sents

    def __len__(self):
        return len(self.data)


def initNetParams(model):
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model


def loss_function(logits, trg_real, padding_idx, Loss_Func):

    pred = logits.contiguous().view(-1, logits.size(-1))
    trg = trg_real.contiguous().view(-1)

    vocab_limit = pred.size(-1)
    if trg.max() >= vocab_limit:
        print(f"⚠️ Target id {trg.max().item()} >= vocab_limit {vocab_limit}, clipping.")
        trg = torch.clamp(trg, max=vocab_limit - 1)

    loss = Loss_Func(pred, trg)
    mask = (trg != padding_idx).type_as(loss.data)
    loss *= mask
    
    return loss.mean()


def valid_step(model, src, fading_noise, pad, Loss_Func, channel):
    
    trg_inp = src[:, :-1] 
    trg_real = src[:, 1:]    
    
    src_padding_mask, trg_padding_mask = create_masks(src, trg_inp, pad)

    encoder_input = src

    Tx = model.encoder(
        input_ids=encoder_input,
        attention_mask=src_padding_mask,
        )   

    channel_enc_inp = model.channel_encoder(Tx)
    fading_signal = channel_Fading(channel_enc_inp, fading_noise, channel) 
    Rx = model.channel_decoder(fading_signal)  
    dec_output = model.decoder(
            input_ids=trg_inp, 
            encoder_hidden_states=Rx, 
            attention_mask=trg_padding_mask, 
            encoder_attention_mask=src_padding_mask,
            )

    logits = model.lm_head(dec_output)
    logits = logits + model.final_logits_bias.to(logits.device)      

    vocab_size = model.decoder.config.vocab_size if hasattr(model, "decoder") else model.mlm_model.config.vocab_size
    if trg_real.max() >= vocab_size:
        print(f"⚠️ Invalid token id {trg_real.max().item()} >= vocab_size {model.config.vocab_size}")
        trg_real = torch.clamp(trg_real, max=model.config.vocab_size - 1)

    loss = loss_function(logits, trg_real, pad, Loss_Func)
    
    return loss.item()


def create_masks(input_ids, target_ids, pad_token):

    encoder_attention_mask = input_ids.ne(pad_token) 
    decoder_attention_mask = target_ids.ne(pad_token) 
    return encoder_attention_mask.to(device), decoder_attention_mask.to(device)


def train_step(model, src, fading_noise, pad, Loss_Func, channel, opt):

    opt.zero_grad()

    trg_inp = src[:, :-1] 
    trg_real = src[:, 1:]

    src_padding_mask, trg_padding_mask = create_masks(src, trg_inp, pad)
        
    encoder_input = src
      
    Tx = model.encoder(
        input_ids=encoder_input,
        attention_mask=src_padding_mask,
        )   

    channel_enc_inp = model.channel_encoder(Tx)
    fading_signal = channel_Fading(channel_enc_inp, fading_noise, channel) 
    Rx = model.channel_decoder(fading_signal)    
    dec_output = model.decoder(
            input_ids=trg_inp, 
            encoder_hidden_states=Rx, 
            attention_mask=trg_padding_mask, 
            encoder_attention_mask=src_padding_mask,
            )

    logits = model.lm_head(dec_output)
    logits = logits + model.final_logits_bias.to(logits.device) 

    vocab_size = model.decoder.config.vocab_size if hasattr(model, "decoder") else model.mlm_model.config.vocab_size
    if trg_real.max() >= vocab_size:
        print(f"⚠️ Invalid token id {trg_real.max().item()} >= vocab_size {model.config.vocab_size}")
        trg_real = torch.clamp(trg_real, max=model.config.vocab_size - 1)

    loss = loss_function(logits.contiguous().view(-1, logits.size(-1)), 
                    trg_real.contiguous().view(-1), 
                    pad, 
                    Loss_Func) 
    
    loss.backward()
    opt.step()

    return loss.item()


def valid_loop(args, config, model, test_data, Loss_Func):

    model.eval()
    test_iterator = DataLoader(test_data, batch_size=args.batch_size, num_workers=os.cpu_count(), pin_memory=True, collate_fn=collate_data) 

    Total_loss = [0 for _ in range(len(config.snr_noise_list))]

    with torch.no_grad():       
        for sents in test_iterator:
            sents = sents.to(device)
            for idx, snr in enumerate(config.snr_noise_list):       
                loss = valid_step(model, sents, SNR_to_noise(snr), config.pad_token_id, Loss_Func, args.channel)          
                Total_loss[idx] += loss/len(test_iterator)

    return Total_loss 


def train_loop(args, config, model, train_data, Loss_Func, opt):    

    model.train()
    train_iterator = DataLoader(train_data, batch_size=args.batch_size, num_workers=os.cpu_count(), pin_memory=True, collate_fn=collate_data, shuffle=True)    
    Total_loss = 0

    for sents in train_iterator:
        sents = sents.to(device)
        noise_std = uniform(0.0, 1.0)
        loss = train_step(model, sents, noise_std, config.pad_token_id, Loss_Func, args.channel, opt) 
        Total_loss += loss / len(train_iterator)
    
    return Total_loss


class Channels():
    def Pass(self, Tx_sig):
        return Tx_sig

    def AWGN(self, Tx_sig, n_var):
        Rx_sig = Tx_sig + torch.normal(0, n_var, size=Tx_sig.shape).to(device)
        return Rx_sig

    def Rayleigh(self, Tx_sig, n_var):

        shape = Tx_sig.shape
        H_real = torch.normal(0, math.sqrt(1/2), size=[1]).to(device)
        H_imag = torch.normal(0, math.sqrt(1/2), size=[1]).to(device)
        H = torch.Tensor([[H_real, -H_imag], [H_imag, H_real]]).to(device)
        Tx_sig = torch.matmul(Tx_sig.view(shape[0], -1, 2), H)
        Rx_sig = self.AWGN(Tx_sig, n_var)  
        # Channel estimation
        Rx_sig = torch.matmul(Rx_sig, torch.inverse(H)).view(shape)

        return Rx_sig
        
    def Rician(self, Tx_sig, n_var, K=1):
        shape = Tx_sig.shape
        mean = math.sqrt(K / (K + 1))
        std = math.sqrt(1 / (K + 1))
        H_real = torch.normal(mean, std, size=[1]).to(device)
        H_imag = torch.normal(mean, std, size=[1]).to(device)
        H = torch.Tensor([[H_real, -H_imag], [H_imag, H_real]]).to(device)
        Tx_sig = torch.matmul(Tx_sig.view(shape[0], -1, 2), H)
        Rx_sig = self.AWGN(Tx_sig, n_var)
        # Channel estimation
        Rx_sig = torch.matmul(Rx_sig, torch.inverse(H)).view(shape)

        return Rx_sig


def PowerNormalize(x):
    
    x_square = torch.mul(x, x)
    power = torch.mean(x_square).sqrt()
    if power > 1:
        x = torch.div(x, power)
    
    return x


def channel_Fading(Tx_sig, n_var, channel='Rayleigh'):

    channels = Channels()
    
    Tx_sig = PowerNormalize(Tx_sig)

    if channel == 'Pass':
        Rx_sig = channels.Pass(Tx_sig)
    elif channel == 'AWGN':
        Rx_sig = channels.AWGN(Tx_sig, n_var)
    elif channel == 'Rayleigh':
        Rx_sig = channels.Rayleigh(Tx_sig, n_var)
    elif channel == 'Rician':
        Rx_sig = channels.Rician(Tx_sig, n_var)
    else:
        raise ValueError("Please choose from AWGN, Rayleigh, and Rician")
    
    return Rx_sig


class ChannelDecoder(nn.Module):
    def __init__(self, in_features, size1, size2):
        super(ChannelDecoder, self).__init__()
        
        self.linear1 = nn.Linear(in_features, size1)
        self.linear2 = nn.Linear(size1, size2)
        self.linear3 = nn.Linear(size2, size1)        
        self.layernorm = nn.LayerNorm(size1, eps=1e-6)
        
    def forward(self, x):
        x1 = self.linear1(x)
        x2 = F.relu(x1)
        x3 = self.linear2(x2)
        x4 = F.relu(x3)
        x5 = self.linear3(x4)
        output = self.layernorm(x1 + x5)

        return output

def SNR_to_noise(snr):
    snr_v = 10 ** (snr / 10)
    noise_std = 1 / np.sqrt(2 * snr_v)
    return noise_std


class GenSC(nn.Module):
    def __init__(self, config):
        super(GenSC, self).__init__()           

        self.shared = nn.Embedding(config.vocab_size, config.d_model, config.pad_token_id)
        self.encoder = Encoder(config, self.shared )
        self.channel_encoder = nn.Sequential(nn.Linear(config.d_model, 256), nn.ReLU(inplace=True), nn.Linear(256, 16))
        self.channel_decoder = ChannelDecoder(16, config.d_model, 512) 
        self.decoder = Decoder(config, self.shared) 
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)  
        self.register_buffer("final_logits_bias", torch.zeros((1, config.vocab_size)))
  

def greedy_decode(model, src, fading_noise, pad, start_symbol, channel, current_threshold):

    src_padding_mask = src.ne(pad) 

    Tx = model.encoder(
        input_ids=src,
        attention_mask=src_padding_mask,
    )
    
    channel_enc_inp = model.channel_encoder(Tx)
    fading_signal = channel_Fading(channel_enc_inp, fading_noise, channel) 
    channel_dec_output = model.channel_decoder(fading_signal)
        
    outputs = torch.ones(src.size(0), 1).fill_(start_symbol).type_as(src.data)
    _, max_len = src.size()

    # 新增：逐步記錄每一步選到的 top-1 機率
    top1_prob_list = []

    for i in range(max_len-1):
        trg_padding_mask = outputs.ne(pad)
        dec_output = model.decoder(
            input_ids=outputs, 
            encoder_hidden_states=channel_dec_output, 
            attention_mask=trg_padding_mask, 
            encoder_attention_mask=src_padding_mask,)
        logits = model.lm_head(dec_output)
        logits = logits + model.final_logits_bias.to(logits.device)
        # 取最後一個 time step 的 logits -> softmax 機率
        probs_last = torch.softmax(logits[:, -1, :], dim=-1)          # [B, V]
        top2_vals, top2_idx = torch.topk(probs_last, k=2, dim=-1)     # 取出最大與第二大機率 [B, 2]
        next_word = top2_idx[:, 0:1]
        # 🔧 修補：避免產生超過 vocab 範圍的非法 token id
        next_word = torch.clamp(next_word, max=Config.vocab_size - 1)   
        # 取出被選中的 token 的機率
        # gather 的 index 要是 [B, 1]，輸出 [B, 1]
        top1_prob = top2_vals[:, 0:1]                                 # 最大機率
        top2_prob = top2_vals[:, 1:1+1]                               # 第二大機率
        top1_prob_list.append(torch.cat([top1_prob, top2_prob], dim=1))  # 每步收集 [B,2]                              
        
        outputs = torch.cat([outputs, next_word], dim=1)

    # 將每步的機率拼成 [B, max_len-1]
    if len(top1_prob_list) > 0:
        top_probs = torch.stack(top1_prob_list, dim=1) # [B, T, 2]
    else:
        top_probs = torch.empty(outputs.size(0), 0, 2, device=outputs.device)

    # outputs[:, 1:] 是生成的內容 (不含 <start>)
    generated_ids = outputs[:, 1:] 


    # 4. 傳入 apply_confidence_mask
    masked_outputs = apply_confidence_mask(
        ids=generated_ids, 
        probs=top_probs,
        config=Config,           # 傳入 Config 類別
        snr_threshold=current_threshold,  # 這是外部傳入的信心門檻 (如 0.9)
        mask_ratio=Config.mask_ratio      # 這是固定的數量上限 (如 0.3)
    )

    # 把 <start> 拼回去回傳 (保持格式一致)
    final_outputs = torch.cat([outputs[:, 0:1], masked_outputs], dim=1)

    return final_outputs, top_probs, outputs


def apply_confidence_mask(ids, probs, config, snr_threshold, mask_ratio):
    """
    不連續掩蔽 (Discontinuous Masking)
    邏輯：優先 Mask 信心最低的 Token，但如果該 Token 的鄰居已被 Mask，則跳過，
    避免產生連續的 <mask_token> <mask_token>。
    """
    # --- 1. 維度處理 (保持不變) ---
    if probs.dim() > ids.dim():
        if probs.size(-1) == 1: probs = probs.squeeze(-1)
        else: probs = probs[:, :, 0] # 取 Top-1 機率
    
    if ids.dim() > probs.dim(): ids = ids.squeeze(-1)
    
    assert ids.shape == probs.shape, f"Shape mismatch! {ids.shape} vs {probs.shape}"

    # --- 2. 建立分數表 (保持不變) ---
    # 分數越低代表越該被 Mask。設為無限大(inf)代表絕對不准 Mask。
    mask_scores = probs.clone()
    
    # [條件 A] 保護特殊 Token (<start>, <pad>, <end>)
    # 注意：這裡使用 config 的設定，若 config 沒有定義則 fallback 到常用 id
    pad_id = getattr(config, 'pad_token_id', 0)
    bos_id = getattr(config, 'bos_token_id', 1) # 假設
    eos_id = getattr(config, 'eos_token_id', 2) # 假設
    
    special_tokens = [pad_id, bos_id, eos_id]
    for token_id in special_tokens:
        mask_scores[ids == token_id] = float('inf')

    # [條件 B] 信心值過高者 ( > snr_threshold) 不需 Mask
    mask_scores[probs > snr_threshold] = float('inf')

    # --- 3. 準備 Mask 邏輯 ---
    batch_size, seq_len = ids.shape
    max_mask_count = int(seq_len * mask_ratio)
    
    masked_ids = ids.clone()
    mask_token_id = getattr(config, 'msk_token_id', 4)  # 取得 Mask Token ID

    if max_mask_count > 0:
        # [步驟 C] 排序候選者
        # 使用 argsort 取得信心值由低到高的索引 (dim=1)
        # sorted_indices[b, 0] 是第 b 句信心最低的 token 位置
        sorted_indices = torch.argsort(mask_scores, dim=1)

        # 建立一個標記最終 Mask 位置的矩陣
        final_mask = torch.zeros_like(ids, dtype=torch.bool)

        # [步驟 D] 迭代篩選 (NMS - Non-Maximum Suppression 概念)
        # 由於需要檢查鄰居狀態，這裡使用 CPU 迴圈處理每一句 (Batch 內運算)
        # 雖然比純 Tensor 慢一點點，但邏輯最準確且 GenSC 推論時 Batch 通常不大
        
        sorted_indices_cpu = sorted_indices.cpu().numpy()
        scores_cpu = mask_scores.cpu().numpy()
        
        for b in range(batch_size):
            count = 0
            # 遍歷該句所有 token (依信心值低 -> 高)
            for idx in sorted_indices_cpu[b]:
                
                # 1. 如果遇到無限大分數，代表剩下的都是高信心或特殊字，直接結束該句
                if scores_cpu[b, idx] == float('inf'):
                    break
                
                # 2. 檢查鄰居是否已被 Mask (Discontinuous Logic)
                is_neighbor_masked = False
                
                # 檢查左邊 (idx - 1)
                if idx > 0 and final_mask[b, idx - 1]:
                    is_neighbor_masked = True
                
                # 檢查右邊 (idx + 1)
                if idx < seq_len - 1 and final_mask[b, idx + 1]:
                    is_neighbor_masked = True
                
                # 3. 只有在鄰居沒被 Mask 時，才 Mask 自己
                if not is_neighbor_masked:
                    final_mask[b, idx] = True
                    count += 1
                
                # 4. 達到數量上限就停止
                if count >= max_mask_count:
                    break
        
        # 將計算好的 mask 應用回去
        masked_ids[final_mask] = mask_token_id
        
    return masked_ids

def compute_accuracy_before_fill(masked_sentences, target_sentences, snr=None):
    """
    計算 masked vs target 的正確 token 數、總 token 數、正確率
    使用空白斷詞，且 <mask> 也算正確。
    若提供 snr，會印出 SNR 的統計結果。
    """
    total_tokens = 0
    correct_tokens = 0

    for masked, tgt in zip(masked_sentences, target_sentences):

        masked_tokens = masked.split()
        tgt_tokens = tgt.split()

        # 保險：避免越界
        L = min(len(masked_tokens), len(tgt_tokens))

        for i in range(L):
            total_tokens += 1

            # <mask> 也視為合法匹配
            if masked_tokens[i] == tgt_tokens[i]:
                correct_tokens += 1

    acc = (correct_tokens / total_tokens * 100) if total_tokens > 0 else 0.0
    
    # 印結果（像 evaluate_filled_accuracy 一樣）
    if snr is not None:
        print(f"[SNR={snr}]：正確率：{acc:.2f}% ({correct_tokens}/{total_tokens})")

    return correct_tokens, total_tokens, acc


def evaluate_masked_accuracy(args, snr_list):
    """
    讀取 masked_SNR{snr}.txt 與 target_SNR{snr}.txt，
    計算填空前 masked vs target 的正確率。
    """
    print("\n===== 填空前 masked vs target 正確率統計 =====")

    for snr in snr_list:

        masked_path = os.path.join(args.output, f"masked_SNR{snr}.txt")
        target_path = os.path.join(args.output, f"target_SNR{snr}.txt")

        # 跳過不存在的檔案
        if not (os.path.exists(masked_path) and os.path.exists(target_path)):
            print(f"[SNR={snr}] 找不到 masked 或 target 檔案，略過。")
            continue

        # 讀檔
        with open(masked_path, "r", encoding="utf-8") as fm, \
             open(target_path, "r", encoding="utf-8") as ft:

            masked_lines = [line.strip() for line in fm.readlines()]
            target_lines = [line.strip() for line in ft.readlines()]

        # 使用剛才的 compute_accuracy_before_fill
        compute_accuracy_before_fill(masked_lines, target_lines, snr=snr)


FORBIDDEN_TOKENS = {
    "<s>", "</s>", "[CLS]", "[SEP]", "<unk>", "<pad>",
    "<start>", "<end>", "=", 
    "< start >","< end >","<start <","<end〉","<start]",
    "Endgroup","= Endgroup","endgroup",
    "start>",  "end>", "<", ">","/", "</","/>", "▁<", "▁>", "▁</", "▁/>",
    "<end t","<start >","<end >","<start","<end","end <"
}

def clean_pred_token(tok: str) -> str:
    tok = tok.replace("Ġ", "")
    return tok

MLM_BATCH_SIZE = 128

# ==========================================
# Llama 填空相關函式 (移植自 train_llama3_mask_sft.py)
# ==========================================

def fill_mask_with_llama_batch(masked_sentences, model, tokenizer, batch_size=64):
    """
    使用微調後的 Llama 模型進行填空。
    Prompt 格式必須與訓練時 (train_llama3_mask_sft.py) 完全一致。
    """
    results = []
    
    # 定義 Prompt 模板 (必須與訓練腳本一致)
    system_prompt = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "Task: Restore the missing words in the sentence.\n"
        "Rules:\n"
        "1. Replace each <mask> with exactly one word.\n"
        "2. Do NOT change any other words.\n"
        "3. Output ONLY the restored sentence with NO preamble.\n"
        "<|eot_id|>"
    )
    user_template = (
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "Input: {masked}\n"
        "<|eot_id|>"
    )
    assistant_header = "<|start_header_id|>assistant<|end_header_id|>\n"

    print(f"   [Llama] Inferencing {len(masked_sentences)} sentences (Batch={batch_size})...")

    for idx in range(0, len(masked_sentences), batch_size):
        batch = masked_sentences[idx : idx + batch_size]
        prompts = []
        
        # 1. 建構 Prompt
        for sent in batch:
            # 訓練時是用 <mask, 這裡直接用
            user_block = user_template.format(masked=sent)
            full_prompt = system_prompt + "\n" + user_block + assistant_header
            prompts.append(full_prompt)

        # 2. Tokenize
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to("cuda")
        
        # 3. Generate
        # Unsloth 推論時，這會使用優化過的 kernel
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs, 
                max_new_tokens=128, # 根據需求調整，通常還原句子不用太長
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id
            )

        # 4. Decode (只取生成部分)
        # generated_ids = output_ids[:, inputs.input_ids.shape[1]:] # 這是標準切法
        # 但有些 tokenizer 行為不同，我們用 batch_decode 全解再切比較保險，或者依賴 unsloth 行為
        
        decoded_batch = tokenizer.batch_decode(output_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        for text in decoded_batch:
            # 簡單後處理：移除多餘空白，並【強制替換換行符號】，確保寫入 txt 時只有單行
            clean_text = text.strip().replace('\n', ' ').replace('\r', '')
            results.append(clean_text)

    return results


def run_llama_on_snr_files(args, snr_list):
    """
    載入 Llama 模型，對所有 SNR 的 masked 檔案進行修復。
    """
    # 設定微調模型的路徑 (預設為訓練腳本的輸出目錄)
    # 如果您的路徑不同，請修改這裡，或從 args 傳入
    ADAPTER_PATH = "./dataset/llama3_8b_mask_sft" 
    
    if not os.path.exists(ADAPTER_PATH):
        print(f"❌ 找不到微調模型路徑: {ADAPTER_PATH}，無法執行 Llama 填空。")
        return

    print("\n" + "="*40)
    print(f"🚀 Loading Fine-tuned Llama from: {ADAPTER_PATH}")
    print("="*40)

    try:
        # 使用 Unsloth 載入模型 (4bit 量化以節省顯存)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = ADAPTER_PATH,
            max_seq_length = 512,
            dtype = None,
            load_in_4bit = True,
        )
        FastLanguageModel.for_inference(model) # 啟用原生推論加速
        
        for snr in snr_list:
            masked_path = os.path.join(args.output, f"masked_SNR{snr}.txt")
            filled_path = os.path.join(args.output, f"filled_SNR{snr}.txt")

            if not os.path.exists(masked_path):
                print(f"[Skip] {masked_path} not found.")
                continue

            print(f"\n[Processing] SNR {snr}: {masked_path} -> {filled_path}")

            with open(masked_path, "r", encoding="utf-8") as f:
                # masked_sentences = [line.strip() for line in f if line.strip()]
                masked_sentences = [line.strip() for line in f]

            if not masked_sentences:
                print("   (File is empty)")
                continue

            # 執行填空
            filled_sentences = fill_mask_with_llama_batch(masked_sentences, model, tokenizer, batch_size=64)

            with open(filled_path, "w", encoding="utf-8") as f:
                for sent in filled_sentences:
                    f.write(sent + "\n")
            
            print(f"   [Done] Saved to {filled_path}")

    except Exception as e:
        print(f"❌ Llama Inference Error: {e}")
    finally:
        # 釋放 Llama 顯存
        print("\nCleaning up Llama model...")
        if 'model' in locals(): del model
        if 'tokenizer' in locals(): del tokenizer
        torch.cuda.empty_cache()
        gc.collect()


def evaluate_filled_accuracy(args, snr_list):
    """
    讀取每個 SNR 的 target_SNR{snr}.txt 與 filled_SNR{snr}.txt，
    對每一句中的每個詞做比對，統計 token 正確匹配率，並印出結果。
    """
    print("\n===== DeBERTa 填空後的正確匹配率統計 =====")
    for snr in snr_list:
        target_path = os.path.join(args.output, f"target_SNR{snr}.txt")
        filled_path = os.path.join(args.output, f"filled_SNR{snr}.txt")

        if not (os.path.exists(target_path) and os.path.exists(filled_path)):
            print(f"[Eval] SNR {snr}: 找不到 target 或 filled 檔案，略過。")
            continue

        total_tokens = 0
        correct_tokens = 0
        total_sentences = 0

        with open(target_path, "r", encoding="utf-8") as ft, \
             open(filled_path, "r", encoding="utf-8") as fp:

            for tgt_line, pred_line in zip(ft, fp):
                tgt_line = tgt_line.strip()
                pred_line = pred_line.strip()
                if not tgt_line or not pred_line:
                    continue

                # 簡單用空白斷詞（和你 performance 裡的做法一致）
                tgt_tokens = tgt_line.split()
                pred_tokens = pred_line.split()

                # 只比較重疊長度，避免長度不一出錯
                L = min(len(tgt_tokens), len(pred_tokens))
                if L == 0:
                    continue

                total_sentences += 1
                total_tokens += L

                for i in range(L):
                    if tgt_tokens[i] == pred_tokens[i]:
                        correct_tokens += 1

        if total_tokens == 0:
            print(f"[Eval] SNR {snr}: 沒有可評估的 token（可能檔案是空的）")
        else:
            acc = correct_tokens / total_tokens
            print(
                f"[Eval] SNR {snr}: token 正確率 = {acc:.4f} "
                f"({correct_tokens}/{total_tokens} tokens，{total_sentences} 句)"
            )

def evaluate_fill_on_mask_slots(args, snr_list):
    """
    只統計『原本是 <mask> 的位置』在填空後有沒有填對。
    """
    print("\n===== DeBERTa 在 <mask> 位置的填空正確率 =====")

    for snr in snr_list:
        masked_path = os.path.join(args.output, f"masked_SNR{snr}.txt")
        filled_path = os.path.join(args.output, f"filled_SNR{snr}.txt")
        target_path = os.path.join(args.output, f"target_SNR{snr}.txt")

        if not (os.path.exists(masked_path) and os.path.exists(filled_path) and os.path.exists(target_path)):
            print(f"[SNR={snr}] 檔案缺失，略過。")
            continue

        with open(masked_path, "r", encoding="utf-8") as fm, \
             open(filled_path, "r", encoding="utf-8") as ff, \
             open(target_path, "r", encoding="utf-8") as ft:
            masked_lines = [l.strip() for l in fm]
            filled_lines = [l.strip() for l in ff]
            target_lines = [l.strip() for l in ft]

        total_slots = 0
        correct_slots = 0

        for masked, filled, tgt in zip(masked_lines, filled_lines, target_lines):
            m_toks = masked.split()
            f_toks = filled.split()
            t_toks = tgt.split()
            L = min(len(m_toks), len(f_toks), len(t_toks))

            for i in range(L):
                if m_toks[i] == "<mask>":
                    total_slots += 1
                    if f_toks[i] == t_toks[i]:
                        correct_slots += 1

        acc = (correct_slots / total_slots * 100) if total_slots > 0 else 0.0
        print(f"[SNR={snr}] mask-slot 正確率：{acc:.2f}%  ({correct_slots}/{total_slots})")


def performance(args, SNR, model, test_iter, chl):

    cos_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').to(device)
    bleu_score_1gram = BleuScore(1,0,0,0)
    testdata = DataLoader(test_iter, batch_size=args.batch_size, num_workers=os.cpu_count(), pin_memory=True, collate_fn=collate_data)
    StoT = SeqtoText(vocab, Config.eos_token_id, Config.msk_token_id)
    bleu, sim = [], []   

    model.eval()
    with torch.no_grad():
        # for epoch in range(len(SNR)):
        Tx_word, Rx_word = [], []            
        save_infor = ""
        # 先把前一次epoch run 的 SNR 分檔清掉
        for snr_val in SNR:
            masked_path = os.path.join(args.output, f"masked_SNR{snr_val}.txt")
            target_path = os.path.join(args.output, f"target_SNR{snr_val}.txt")
            gensc_path = os.path.join(args.output, f"Gensc_SNR{snr_val}.txt")  # ⭐ 新增
            if os.path.exists(masked_path): os.remove(masked_path)
            if os.path.exists(target_path): os.remove(target_path)
            if os.path.exists(gensc_path):  os.remove(gensc_path) # ⭐ 新增

        for snr in tqdm(SNR, desc=f'SNR {chl} - {epoch+1}/{len(SNR)}', total=len(SNR)):
            input_word, word, target_word = [], [], []
            low_conf_total = 0
            low_conf_correct = 0 
            all_conf_vals = []

            # 根據當前 SNR 取得設定好的閾值
            current_thresh = Config.snr_thresholds.get(snr, 0.9) # 預設 0.9 以防找不到 key

            # --- 區塊 1: 統計分佈 ---
            for sents in testdata:
                sents = sents.to(device)

                # 接收三個回傳值
                pred_ids, top1_probs, _ = greedy_decode(
                    model, sents, SNR_to_noise(snr), Config.pad_token_id, Config.bos_token_id, chl, 
                    current_threshold=current_thresh
                )

                # 1) 排除 <pad>
                basic_valid = pred_ids[:, 1:].ne(Config.pad_token_id)

                # 2) 排除 <eos>
                if Config.eos_token_id is not None:
                    eos_hit = pred_ids[:, 1:].eq(Config.eos_token_id) 
                    reached_eos, _ = torch.cummax(eos_hit.int(), dim=1)
                    pre_eos_mask = reached_eos.eq(0)
                else:
                    pre_eos_mask = torch.ones_like(basic_valid, dtype=torch.bool) # 修正變數

                top1_probs_only = top1_probs[:, :, 0]
                
                # 修改統計邏輯：只判斷是否大於閾值 (移除 high_conf 判斷)
                final_mask = (basic_valid & pre_eos_mask &
                    (top1_probs_only >= current_thresh)
                )
                
                kept = top1_probs_only[final_mask]
                if kept.numel() > 0:
                    all_conf_vals.append(kept.detach().cpu())


            # ===== 這個 SNR 跑完整個 testdata 後，統計 10% 直方圖並輸出 =====
            if len(all_conf_vals) > 0:
                all_conf_tensor = torch.cat(all_conf_vals, dim=0)          # [N_all_valid_tokens]
                conf_kept = all_conf_tensor.numpy()                         # to numpy

                bins = np.linspace(0.0, 1.0, 11)                            # 0.0, 0.1, …, 1.0
                hist, _ = np.histogram(conf_kept, bins=bins)
                total = int(hist.sum())
                percent = (hist / max(total, 1)) * 100.0

                print(f"\n=== [SNR {snr} dB] Token Confidence Distribution (valid tokens only) ===")
                for i in range(len(hist)):
                    low = int(bins[i] * 100)
                    high = int(bins[i+1] * 100)
                    bar = '#' * int(percent[i] // 2)  # 50 個 # = 100%
                    print(f"{low:>3d}–{high:>3d}% : {hist[i]:>7d} tokens  ({percent[i]:6.2f}%)  {bar}")
            else:
                print(f"\n=== [SNR {snr} dB] Token Confidence Distribution ===")
                print("沒有有效的 token 可以統計（可能都是 <pad> 或馬上 <eos>）")

            # ====== 統計正確匹配率 ======
            for iters, sents in enumerate(testdata):
                sents = sents.clone().detach().to(device)
                
                # 傳入 current_thresh
                out, probs, _ = greedy_decode(
                    model, sents, SNR_to_noise(snr), Config.pad_token_id, Config.bos_token_id, chl,
                    current_threshold=current_thresh
                )
                
                pred_tokens = out.cpu().numpy().tolist()
                true_tokens = sents.cpu().numpy().tolist()
                probs_np = probs.cpu().numpy()

                for b in range(len(pred_tokens)):
                    pred_seq = pred_tokens[b][1:]  
                    true_seq = true_tokens[b][1:]
                    prob_seq = probs_np[b]

                    L = min(len(pred_seq), len(true_seq), len(prob_seq))
                    if abs(len(pred_seq) - len(true_seq)) > 5: continue

                    for i in range(L):
                        p1 = prob_seq[i][0]

                        if true_seq[i] in [Config.pad_token_id, Config.eos_token_id]:
                            continue   

                        # ⭐ 修改邏輯：使用當前 SNR 的閾值
                        if p1 >= current_thresh:
                            low_conf_total += 1
                            if pred_seq[i] == true_seq[i]:
                                low_conf_correct += 1

            if low_conf_total > 0:
                acc_low_conf = low_conf_correct / low_conf_total * 100
            else:
                acc_low_conf = 0.0

            # ⭐ 修改 print 訊息，顯示當前使用的 threshold
            print(f"[SNR {snr} dB] (閾值設為 {current_thresh}) 保留的token 總數: {low_conf_total}, 正確: {low_conf_correct}, 準確率: {acc_low_conf:.2f}%")

            # --- 區塊 3: 匯出預測句子 ---
            for iters, sents in enumerate(testdata):
                sents = sents.to(device)
                target = sents[:,1:]

                # ⭐ 傳入 current_thresh
                pred_ids, top1_probs, unmasked_ids = greedy_decode(model, sents, SNR_to_noise(snr),
                                                    Config.pad_token_id, Config.bos_token_id, chl,
                                                    current_threshold=current_thresh)
                
                # 處理 Masked 版本
                sentences = pred_ids[:, 1:].cpu().numpy().tolist()
                prediction_string = list(map(StoT.sequence_to_text, sentences))
                word = word + prediction_string

                # 處理 Target 版本 (原本的邏輯)
                target_sent = target.cpu().numpy().tolist()
                result_string = list(map(StoT.sequence_to_text, target_sent))
                target_word = target_word + result_string

                # ⭐ 新增：處理 Unmasked (GenSC Raw) 版本
                raw_sentences = unmasked_ids[:, 1:].cpu().numpy().tolist() # 去掉 <start>
                raw_string = list(map(StoT.sequence_to_text, raw_sentences))

                # 寫入檔案
                masked_path = os.path.join(args.output, f"masked_SNR{snr}.txt")
                target_path = os.path.join(args.output, f"target_SNR{snr}.txt")
                gensc_path = os.path.join(args.output, f"Gensc_SNR{snr}.txt")

                with open(masked_path, "a", encoding="utf-8") as f_mask, \
                        open(target_path, "a", encoding="utf-8") as f_tgt, \
                        open(gensc_path, "a", encoding="utf-8") as f_gensc:
                    
                    # 使用 zip 同時寫入三種檔案
                    for pred_line, tgt_line, raw_line in zip(prediction_string, result_string, raw_string):
                        f_mask.write(pred_line + "\n")
                        f_tgt.write(tgt_line + "\n")
                        f_gensc.write(raw_line + "\n")
            
            Tx_word.append(word)
            Rx_word.append(target_word)

        # with open(args.output + f'Text{epoch}.txt', 'w') as info:
        #     info.write(save_infor)

        bleu_scores, simi_scores = [], []            

        for sent1, sent2 in zip(Tx_word, Rx_word):
            
            bleu_scores.append(bleu_score_1gram.compute_bleu_score(sent1, sent2)) 
            cs_sc = []
            for s1, s2 in zip(sent1, sent2):
                sw1 = remove_tags(s1)
                sw2 = remove_tags(s2)
                embedding_1= cos_model.encode(sw1, convert_to_tensor=True)
                embedding_2 = cos_model.encode(sw2, convert_to_tensor=True)
                cs_sc.extend(util.pytorch_cos_sim(embedding_1, embedding_2).cpu().numpy().tolist()[0])
            simi_scores.append(cs_sc)

        bleu_score = np.mean(np.array(bleu_scores), axis=1)
        simi_score = np.mean(np.array(simi_scores), axis=1)
        print(f"BELU SCORE ({epoch+1}) : ", ' '.join(['{:.4f}'.format(x) for x in bleu_score]))
        print(f"SIMI SCORE ({epoch+1}) : ", ' '.join(['{:.4f}'.format(x) for x in simi_score]))
        bleu.append(bleu_score)
        sim.append(simi_score)

    return np.mean(np.array(bleu), axis=0), np.mean(np.array(sim), axis=0)


class BleuScore():
    def __init__(self, w1, w2, w3, w4):
        self.w1 = w1 # 1-gram weights
        self.w2 = w2 # 2-grams weights
        self.w3 = w3 # 3-grams weights
        self.w4 = w4 # 4-grams weights
        self.weights = (w1, w2, w3, w4)
    
    def adjust_weights(self):
        weights = (self.w1, self.w2, self.w3, self.w4)
        return tuple(w for w in weights if w != 0.0)

    def compute_bleu_score(self, real, predicted):
        adjust_weights = self.adjust_weights()
        score = []
        for (sent1, sent2) in zip(real, predicted):
            sent1 = remove_tags(sent1).split()
            sent2 = remove_tags(sent2).split()
            score.append(sentence_bleu([sent1], sent2, weights=adjust_weights))

        return score
    
    def score(self, reference, hypothesis):
        """計算單一句子的 BLEU"""
        reference = reference.split()
        hypothesis = hypothesis.split()
        try:
            bleu = sentence_bleu([reference], hypothesis, weights=self.weights)
        except:
            bleu = 0.0
        return bleu

    def compute_bleu(self, references, hypotheses):
        """
        計算多句子的平均 BLEU。
        references: List[str]
        hypotheses: List[str]
        """
        assert len(references) == len(hypotheses), "句數不一致！"

        bleu_list = []
        for ref, hyp in zip(references, hypotheses):
            bleu_list.append(self.score(ref, hyp))

        if len(bleu_list) == 0:
            return 0.0

        return sum(bleu_list) / len(bleu_list)


class SeqtoText:
    def __init__(self, vocb_dictionary, eos_token, msk_token_id=None):
        self.reverse_word_map = dict(zip(vocb_dictionary.values(), vocb_dictionary.keys()))
        self.eos_token = eos_token
        self.msk_token_id = msk_token_id
        
    def sequence_to_text(self, list_of_indices):
        words = []
        for idx in list_of_indices:
            if idx == self.eos_token:
                break
            else:
                word = self.reverse_word_map.get(idx)
                if word is not None:
                    words.append(word)
                else:
                    # 特別處理：如果是 mask id，直接輸出 "<mask>"
                    if self.msk_token_id is not None and idx == self.msk_token_id:
                        words.append("<mask>")
                    else:
                        print("⚠️ unknown id:", idx)
                        words.append("<unk>")
        return ' '.join(words)


def collate_data(batch):

    batch_size = len(batch)
    max_len = max(map(lambda x: len(x), batch))
    sents = np.ones((batch_size, max_len), dtype=np.int64) * Config.pad_token_id
    sort_by_len = sorted(batch, key=lambda x: len(x), reverse=True)

    for i, sent in enumerate(sort_by_len):
        length = len(sent)
        sents[i, :length] = sent 

    return  torch.from_numpy(sents)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_args():
    parser = argparse.ArgumentParser(description="Model Training Arguments")
    parser.add_argument('--batch_size', type=int, default=128, help="Batch size for training")
    parser.add_argument('--channel', type=str, default='Rayleigh', help="Channel type")
    parser.add_argument('--early_stop', type=int, default=1 , help="Early stopping criteria")
    parser.add_argument('--checkpoint_path', type=str, default=os.path.join(os.getcwd(), 'pretrained_model/'), help="Path to save checkpoint")
    parser.add_argument('--checkpoint_name', type=str, default='checkpoint.pth', help="Checkpoint file name")
    parser.add_argument('--data_path', type=str, default=os.path.join(os.getcwd(), 'dataset/'), help="Dataset path")
    parser.add_argument('--output', type=str, default=os.path.join(os.getcwd(), 'output/'), help="Output path")

    return parser.parse_args()


#  Sentence-BERT 模型（只載一次）
# sbert = SentenceTransformer("all-mpnet-base-v2").to(device)
sbert =SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').to(device)


#  統一對所有 filled_SNR{snr}.txt 做 BLEU / Similar
def evaluate_all_snr_bleu_sim(snr_list):
    """
    使用你 GenSC_MLM.py 中的 BleuScore() 計算 filled 與 target 的 BLEU，
    並加上 Similarity score。
    """
    print("\n==============================")
    print("   📊 Final BLEU & Similarity (Filled vs Target)")
    print("==============================")

    # ← 依照你原本的 BLEU 權重初始化
    bleu_cal = BleuScore(1,0,0,0)

    overall_bleu = []
    overall_sim  = []

    for snr in snr_list:

        filled_path = os.path.join(args.output, f"filled_SNR{snr}.txt")
        target_path = os.path.join(args.output, f"target_SNR{snr}.txt")

        if not (os.path.exists(filled_path) and os.path.exists(target_path)):
            print(f"[SNR {snr}] ❌ 找不到 filled 或 target 檔案，跳過。")
            continue

        with open(filled_path, "r", encoding="utf-8") as f1:
            pred_lines = [x.strip() for x in f1]
        with open(target_path, "r", encoding="utf-8") as f2:
            tgt_lines = [x.strip() for x in f2]

        if len(pred_lines) != len(tgt_lines):
            print(f"[SNR {snr}] ❌ 預測句數與目標句數行數不一致，跳過")
            continue

        # ============================
        #  BLEU 計算（使用你的 BleuScore 類別）
        # ============================
        bleu = bleu_cal.compute_bleu(pred_lines, tgt_lines)
        overall_bleu.append(bleu)

        # ============================
        #  Similarity 計算（逐句）
        # ============================
        sim_list = []
        for pred, tgt in zip(pred_lines, tgt_lines):
            emb1 = sbert.encode(pred, convert_to_tensor=True, device=device)
            emb2 = sbert.encode(tgt, convert_to_tensor=True, device=device)
            sim = util.cos_sim(emb1, emb2).item()
            sim_list.append(sim)

        avg_sim = sum(sim_list) / len(sim_list)
        overall_sim.append(avg_sim)

        print(f"\n--- SNR={snr} ---")
        print(f"BLEU score       : {bleu:.4f}")
        print(f"Similarity score : {avg_sim:.4f}")

    print("\n==============================")
    print("      📌 Overall Average")
    print("==============================")

    if overall_bleu:
        print(f"Average BLEU       : {sum(overall_bleu)/len(overall_bleu):.4f}")
        print(f"Average Similarity : {sum(overall_sim)/len(overall_sim):.4f}")
    else:
        print("⚠️ 沒有任何 SNR 計算到 BLEU/Similar")


args = get_args()

if not os.path.exists(args.checkpoint_path):
    os.makedirs(args.checkpoint_path)
if not os.path.exists(args.output):
    os.makedirs(args.output)

train_data = LoadDataset('train')
test_data = LoadDataset('test')

# vocab = json.load(open(args.data_path + 'vocab.json', 'r'))
Config.vocab_size = len(vocab)
Config.bos_token_id = vocab["<start>"]
Config.pad_token_id = vocab['<pad>'] 
Config.eos_token_id = vocab['<end>']
Config.msk_token_id = vocab['<mask>']

print("trian max lenght :", max(map(lambda x: len(x), train_data.data)),"test max lenght :", max(map(lambda x: len(x), test_data.data)))
print("Vab sizes : ", Config.vocab_size, '-', True if len(vocab) == Config.vocab_size else False)
print("BOS token : ", Config.bos_token_id, '-', True if vocab['<start>'] == Config.bos_token_id else False)
print("PAD token : ", Config.pad_token_id, '-', True if vocab['<pad>'] == Config.pad_token_id else False)
print("EOS token : ", Config.eos_token_id, '-', True if vocab['<end>'] == Config.eos_token_id else False)
print("MSK token : ", Config.msk_token_id, '-', True if vocab['<mask>'] == Config.msk_token_id else False)
print("Fading Channel : ", args.channel)

model = GenSC(Config).to(device)
# 模型初始化
# model = initNetParams(model)
pytorch_total_params = sum(p.numel() for p in model.parameters())

try :
    pretrain_model_path = os.path.join(args.checkpoint_path, args.checkpoint_name)
    model.load_state_dict(torch.load(pretrain_model_path, weights_only=True))
    info = f'Use pre-train model'

except:
    initNetParams(model)  
    info = f'Model init Net Params'

print(f'{info} with {args.channel} fading channel with parameters {pytorch_total_params}')

Loss_Func = nn.CrossEntropyLoss(reduction = 'none')
optimizer = torch.optim.AdamW(model.parameters(),1e-4, betas=(0.9, 0.99), eps=1e-8, weight_decay = 1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',factor=0.75, patience=5)

temp, save_target = 0, [float('inf') for _ in range(len(Config.snr_noise_list))]
train_list, test_list = [], []
epoch = 0
start_time = time.time()

while temp < args.early_stop:
    epoch += 1
    save_model = False
    train_loss = train_loop(args, Config, model, train_data, Loss_Func, optimizer)
    valid_loss = valid_loop(args, Config, model, test_data, Loss_Func)
    train_list.append(train_loss)        
    test_list.append(valid_loss)            
        
    if sum(valid_loss) < sum(save_target) and valid_loss[0] < save_target[0]:
        
        temp = 0  
        save_model = True      

        for idx, value in enumerate(save_target):
            save_target[idx] = valid_loss[idx]

        with open(args.checkpoint_path + args.checkpoint_name , 'wb') as f:
            torch.save(model.state_dict(), f)
                
    else:
        temp += 1    
        scheduler.step(valid_loss[-1])              

    print('Epoch {} - {} times'.format(epoch + 1, temp) + (" ( Model saving ... ) " if save_model else ""))
    print('Valida loss :',' '.join(['{:.4f}'.format(x) for x in valid_loss]))
    print('Saving loss :',' '.join(['{:.4f}'.format(x) for x in save_target]))
        
end_time = time.time()     
elapsed_time = end_time - start_time
hours = int(elapsed_time // 3600)
minutes = int((elapsed_time % 3600) // 60)
seconds = int(elapsed_time % 60)   

plt.plot(range(1,len(train_list)+1), train_list)
plt.plot(range(1,len(test_list)+1), test_list, linestyle="--")
plt.legend(['Train Loss',"Valid Loss"])
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title(f'Training Loss')
plt.savefig(args.output+f'Lossimg')
plt.clf() 

os.environ["TOKENIZERS_PARALLELISM"] = "false"           
model.load_state_dict(torch.load(os.path.join(args.checkpoint_path, args.checkpoint_name), weights_only=True)) 
bleu_score ,similar_score = performance(args, Config.snr_noise_list, model, test_data, args.channel)
print(f'bleu_score',' '.join(['{:.4f}'.format(x) for x in bleu_score]))
print(f'simi_score',' '.join(['{:.4f}'.format(x) for x in similar_score])) 

# 填空前 masked vs target 準確率
evaluate_masked_accuracy(args, Config.snr_noise_list)
# 執行 Llama 填空 (取代原本的 run_deberta_on_snr_files)
run_llama_on_snr_files(args, Config.snr_noise_list)
# 讀 filled_SNR{snr}.txt 與 target_SNR{snr}.txt，比對每個 token 的正確率
evaluate_filled_accuracy(args, Config.snr_noise_list)
# 只看 mask 位置
evaluate_fill_on_mask_slots(args, Config.snr_noise_list)  
# 所有 SNR 都預測完 → 統一計算 BLEU & Similar
evaluate_all_snr_bleu_sim(Config.snr_noise_list)

plt.plot(list(range(len(bleu_score.tolist()))), bleu_score.tolist(), marker='o') 
plt.xlabel('SNR')
plt.ylabel('BleuScore')
plt.xticks(list(range(len(bleu_score.tolist()))), Config.snr_noise_list)
plt.yticks(np.linspace(0,1,11))
plt.title(f'BleuScore')
plt.savefig(args.output+f'BleuScore_img')
plt.clf()

plt.plot(list(range(len(similar_score.tolist()))), similar_score.tolist(), marker='o') 
plt.xlabel('SNR')
plt.ylabel('SimilarScore')
plt.xticks(list(range(len(similar_score.tolist()))), Config.snr_noise_list) 
plt.yticks(np.linspace(0,1,11))
plt.title(f'SimilarScore')
plt.savefig(args.output+f'SimilarScore_img')
plt.clf()

bleu_score_dict = {}
bleu_score_dict['Channel'] = args.channel
bleu_score_dict['BleuScore'] = bleu_score.tolist()
bleu_score_dict['SimilarScore'] = similar_score.tolist()
bleu_score_dict['Total_params'] = pytorch_total_params  
bleu_score_dict['TrainingTime'] = f"{hours} hrs, {minutes} mins, {seconds} secs"

df = pd.DataFrame.from_dict(bleu_score_dict, orient='index')
df.to_csv(args.output+f'summary.csv')
