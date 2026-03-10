'''
使用『動態機率融合 (Dynamic Logit Ensembling / Fallback Ensembling)』
不再mask任何token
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
    # 動態機率融合 (Llama 救援) 的專屬觸發門檻，數值越低 Llama 越少介入 (推理越快)
    fallback_threshold = 0.3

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
  

def greedy_decode(model, src, fading_noise, pad, start_symbol, channel, current_threshold, 
                  llama_model=None, llama_tokenizer=None, vocab=None, StoT=None):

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
        
        # 取得 GenSC 的 softmax 機率
        probs_last = torch.softmax(logits[:, -1, :], dim=-1)          # [B, V]
        
        # 取得 GenSC 的 Top-10 預測
        top10_vals, top10_idx = torch.topk(probs_last, k=10, dim=-1)  # [B, 10]
        top1_prob = top10_vals[:, 0:1]                                # [B, 1]
        
        next_word = top10_idx[:, 0:1].clone() # 預設使用 GenSC 的 Top-1

        # =========================================================
        # ⭐ 動態機率融合 (Dynamic Logit Ensembling) 機制 - 批次化加速版
        # =========================================================
        # 檢查這個 Batch 裡面有沒有哪句話的信心值低於設定門檻
        fallback_thresh = getattr(Config, 'fallback_threshold', 0.3)

        # 檢查這個 Batch 裡面有沒有哪句話的信心值低於「救援門檻」
        if llama_model is not None and (top1_prob < fallback_thresh).any():
            
            # 1. 找出所有需要 LLaMA 救援的 Batch Index
            low_conf_mask = (top1_prob[:, 0] < fallback_thresh)
            rescue_indices = low_conf_mask.nonzero(as_tuple=True)[0].tolist()
            
            prompts = []
            gensc_cands_list = []

            # 2. 收集這些句子的資訊
            for b in rescue_indices:
                # 整理 GenSC 的 Top-10 (單字 : 加權機率)
                gensc_candidates = {}
                for k in range(10):
                    idx = top10_idx[b, k].item()
                    prob = top10_vals[b, k].item()
                    word = StoT.sequence_to_text([idx]).strip().lower()
                    gensc_candidates[word] = prob * 0.6  # GenSC 佔 0.6
                gensc_cands_list.append(gensc_candidates)

                # 將已生成的句子轉回文字 (作為 LLaMA 的 Prefix)
                prefix_ids = outputs[b, 1:].tolist() # 略過 <start>
                prefix_text = StoT.sequence_to_text(prefix_ids)
                
                # 建議加上引導詞，避免 LLaMA 搞不清楚狀況
                prompt_text = "The" if len(prefix_text.strip()) == 0 else prefix_text
                prompts.append(prompt_text)

            # 3. ⭐ 批量呼叫 LLaMA (一次解決所有低信心句子) ⭐
            # 為了讓模型預測下一個字，我們必須使用 Left Padding (讓最後一個 token 貼齊右邊)
            original_padding_side = llama_tokenizer.padding_side
            if llama_tokenizer.padding_side != "left":
                llama_tokenizer.padding_side = "left"
                
            llama_inputs = llama_tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(outputs.device)
            
            with torch.inference_mode():
                llama_out = llama_model(**llama_inputs)
                # 取出每個 prompt 的最後一個 token 的 logits
                llama_logits = llama_out.logits[:, -1, :] 
                llama_probs = torch.softmax(llama_logits, dim=-1)
                l_top10_vals, l_top10_idx = torch.topk(llama_probs, k=10, dim=-1)

            # 恢復原本的 padding 設定
            llama_tokenizer.padding_side = original_padding_side

            # 4. 處理結果並與 GenSC 融合
            for i, b in enumerate(rescue_indices):
                llama_candidates = {}
                for k in range(10):
                    idx = l_top10_idx[i, k].item()
                    prob = l_top10_vals[i, k].item()
                    # 解碼並清理 LLaMA 的 subword
                    word = llama_tokenizer.decode([idx]).strip().lower()
                    if word: # 避免空字串
                        llama_candidates[word] = prob * 0.4  # LLaMA 佔 0.4

                gensc_candidates = gensc_cands_list[i]

                # 聯集並分數相加
                merged_scores = {}
                for w, p in gensc_candidates.items():
                    merged_scores[w] = merged_scores.get(w, 0.0) + p
                for w, p in llama_candidates.items():
                    merged_scores[w] = merged_scores.get(w, 0.0) + p

                # 選出總分最高的單字
                best_word = max(merged_scores, key=merged_scores.get)

                # 將最高分的單字轉回 GenSC 的 Token ID
                best_idx = vocab.get(best_word, None)
                if best_idx is not None:
                    next_word[b, 0] = best_idx
                else:
                    next_word[b, 0] = top10_idx[b, 0] # Fallback
        # =========================================================

        # 記錄供後續使用的機率 (這裡維持原樣，供 Mask 判斷使用)
        top1_prob_list.append(torch.cat([top10_vals[:, 0:1], top10_vals[:, 1:2]], dim=1))                              
        
        # 將決定的字接回 outputs
        outputs = torch.cat([outputs, next_word], dim=1)

    # 將每步的機率拼成 [B, max_len-1]
    if len(top1_prob_list) > 0:
        top_probs = torch.stack(top1_prob_list, dim=1) # [B, T, 2]
    else:
        top_probs = torch.empty(outputs.size(0), 0, 2, device=outputs.device)

    # 直接回傳最終生成的 outputs 與機率，不需要再做 Confidence Masking
    return outputs, top_probs


def performance(args, SNR, model, test_iter, chl, llama_model=None, llama_tokenizer=None):
    cos_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').to(device)
    bleu_score_1gram = BleuScore(1,0,0,0)
    testdata = DataLoader(test_iter, batch_size=args.batch_size, num_workers=os.cpu_count(), pin_memory=True, collate_fn=collate_data)
    StoT = SeqtoText(vocab, Config.eos_token_id, Config.msk_token_id)
    bleu, sim = [], []   

    model.eval()
    with torch.no_grad():
        Tx_word, Rx_word = [], []            
        
        # 準備檔案
        for snr_val in SNR:
            pred_path = os.path.join(args.output, f"pred_SNR{snr_val}.txt")
            target_path = os.path.join(args.output, f"target_SNR{snr_val}.txt")
            if os.path.exists(pred_path): os.remove(pred_path)
            if os.path.exists(target_path): os.remove(target_path)

        for epoch in range(1): # (維持結構)
            for snr in tqdm(SNR, desc=f'SNR {chl}', total=len(SNR)):
                word, target_word = [], []
                rescue_total = 0
                rescue_correct = 0 
                
                # 取得動態融合門檻
                fallback_thresh = getattr(Config, 'fallback_threshold', 0.3)

                for iters, sents in enumerate(testdata):
                    sents = sents.to(device)
                    target = sents[:, 1:]

                    # 【唯一一次】呼叫 greedy_decode
                    pred_ids, top_probs = greedy_decode(
                        model, sents, SNR_to_noise(snr), Config.pad_token_id, Config.bos_token_id, chl, 
                        current_threshold=fallback_thresh, llama_model=llama_model, llama_tokenizer=llama_tokenizer, vocab=vocab, StoT=StoT
                    )

                    # --- 統計 LLaMA 救援正確率 ---
                    pred_tokens = pred_ids.cpu().numpy().tolist()
                    true_tokens = sents.cpu().numpy().tolist()
                    probs_np = top_probs.cpu().numpy()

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
                            
                            # 如果機率小於門檻，代表 LLaMA 出手救援了
                            if p1 < fallback_thresh: 
                                rescue_total += 1
                                if pred_seq[i] == true_seq[i]:
                                    rescue_correct += 1

                    # --- 匯出預測句子 ---
                    sentences = pred_ids[:, 1:].cpu().numpy().tolist()
                    prediction_string = list(map(StoT.sequence_to_text, sentences))
                    word.extend(prediction_string)

                    target_sent = target.cpu().numpy().tolist()
                    result_string = list(map(StoT.sequence_to_text, target_sent))
                    target_word.extend(result_string)

                    # 寫入文字檔備查
                    pred_path = os.path.join(args.output, f"pred_SNR{snr}.txt")
                    target_path = os.path.join(args.output, f"target_SNR{snr}.txt")
                    with open(pred_path, "a", encoding="utf-8") as f_pred, \
                         open(target_path, "a", encoding="utf-8") as f_tgt:
                        for pred_line, tgt_line in zip(prediction_string, result_string):
                            f_pred.write(pred_line + "\n")
                            f_tgt.write(tgt_line + "\n")
                
                if rescue_total > 0:
                    acc_rescue = rescue_correct / rescue_total * 100
                else:
                    acc_rescue = 0.0
                print(f"\n[SNR {snr} dB] LLaMA救援字數: {rescue_total}, 正確: {rescue_correct}, 救援準確率: {acc_rescue:.2f}%")

                Tx_word.append(word)
                Rx_word.append(target_word)

            # 計算最終 BLEU 與 Similar (直接利用剛才的結果)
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
            print(f"BLEU SCORE : ", ' '.join(['{:.4f}'.format(x) for x in bleu_score]))
            print(f"SIMI SCORE : ", ' '.join(['{:.4f}'.format(x) for x in simi_score]))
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
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size for training")
    parser.add_argument('--channel', type=str, default='Rayleigh', help="Channel type")
    parser.add_argument('--early_stop', type=int, default=10 , help="Early stopping criteria")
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

ADAPTER_PATH ="./dataset/llama3_8b_domain_adapt"
print(f"\n🚀 Loading Llama for Dynamic Ensembling from: {ADAPTER_PATH}")
llama_model, llama_tokenizer = FastLanguageModel.from_pretrained(
    model_name = ADAPTER_PATH,
    max_seq_length = 512,
    dtype = None,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(llama_model)

# 執行合併後的效能評估 (所有分數一次算完)
bleu_score ,similar_score = performance(
    args, Config.snr_noise_list, model, test_data, args.channel,
    llama_model=llama_model, llama_tokenizer=llama_tokenizer
)

print("\nCleaning up Llama model...")
del llama_model
del llama_tokenizer
torch.cuda.empty_cache()
gc.collect()

print("\n==============================")
print("      📌 Overall Average")
print("==============================")
print(f'Final BleuScore :',' '.join(['{:.4f}'.format(x) for x in bleu_score]))
print(f'Final SimiScore :',' '.join(['{:.4f}'.format(x) for x in similar_score])) 

# 畫圖
plt.plot(list(range(len(bleu_score.tolist()))), bleu_score.tolist(), marker='o') 
plt.xlabel('SNR')
plt.ylabel('BleuScore')
plt.xticks(list(range(len(bleu_score.tolist()))), Config.snr_noise_list)
plt.yticks(np.linspace(0,1,11))
plt.title('BleuScore')
plt.savefig(args.output+'BleuScore_img.png')
plt.clf()

plt.plot(list(range(len(similar_score.tolist()))), similar_score.tolist(), marker='o') 
plt.xlabel('SNR')
plt.ylabel('SimilarScore')
plt.xticks(list(range(len(similar_score.tolist()))), Config.snr_noise_list) 
plt.yticks(np.linspace(0,1,11))
plt.title('SimilarScore')
plt.savefig(args.output+'SimilarScore_img.png')
plt.clf()

# 存 CSV
bleu_score_dict = {}
bleu_score_dict['Channel'] = args.channel
bleu_score_dict['BleuScore'] = bleu_score.tolist()
bleu_score_dict['SimilarScore'] = similar_score.tolist()
bleu_score_dict['Total_params'] = pytorch_total_params  
bleu_score_dict['TrainingTime'] = f"{hours} hrs, {minutes} mins, {seconds} secs"

df = pd.DataFrame.from_dict(bleu_score_dict, orient='index')
df.to_csv(args.output+'summary.csv')
