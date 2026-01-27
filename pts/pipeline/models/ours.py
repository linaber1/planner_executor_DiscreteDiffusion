from typing import Dict

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import torch.nn.functional as F
import numpy as np
import os
from .modeling_llada import LLaDAModelLM
from torch import nn


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens


@ torch.no_grad()
def generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336):
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                y = model(x_)
                hidden_states = y.hidden_states
                logits = y.logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                y = model(x)
                hidden_states = y.hidden_states
                logits = y.logits
                

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]
    return x, hidden_states

class OurDualModel:
    def __init__(self, diff_id: str, llm_id: str, max_new_latents: int = 128, 
                 max_new_tokens=128, temperature: float = 0, do_sample: bool = False, **kwargs):
        self.diff_id = diff_id
        self.llm_id = llm_id
        self.max_new_latents = max_new_latents
        self.max_new_tokens = max_new_tokens
        
        self.temperature = temperature
        self.do_sample = do_sample
         
        self.diff_tokenizer = AutoTokenizer.from_pretrained(diff_id, trust_remote_code=True)
        self.diff_model = LLaDAModelLM.from_pretrained(
            diff_id,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to("cuda").eval()
        self.llm_tokenizer = AutoTokenizer.from_pretrained(llm_id, use_fast=True)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            llm_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
        # Latents projector: 4096 -> bottleneck -> hidden_size
        # Load from the training checkpoint (before merge) which has the trained projector
        hidden_size = self.llm_model.config.hidden_size
        self.bottleneck_dim = 1024
        self.latents_projector = nn.Sequential(
            nn.Linear(4096, self.bottleneck_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.bottleneck_dim, hidden_size),
        ).to("cuda").to(torch.bfloat16)
        
        # Try to load trained projector from checkpoint
        import json
        checkpoint_path = "models/pts-lora/checkpoint-4340"
        config_path = f"{checkpoint_path}/config.json"
        if os.path.exists(config_path):
            try:
                # Load the full training checkpoint model to get the projector
                from transformers import AutoModel
                ckpt_model = AutoModel.from_pretrained(
                    checkpoint_path,
                    torch_dtype=torch.bfloat16,
                    device_map="cpu",
                    trust_remote_code=True
                )
                if hasattr(ckpt_model, 'latents_projector'):
                    print("[INFO] Loading trained latents_projector from checkpoint-4340")
                    self.latents_projector.load_state_dict(ckpt_model.latents_projector.state_dict())
                else:
                    print("[WARNING] Checkpoint does not have latents_projector")
            except Exception as e:
                print(f"[WARNING] Could not load projector from checkpoint: {e}")
        else:
            print("[WARNING] Checkpoint not found; using randomly initialized projector")

    def generate_plan(self, prompt: str, **kwargs) -> Dict:
        print(f"Generating Plan for {prompt}")
        m = [{"role": "user", "content": prompt}]
        prompt = self.diff_tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
        input_ids = self.diff_tokenizer(prompt)['input_ids']
        input_ids = torch.tensor(input_ids).to("cuda").unsqueeze(0)
        input_length = input_ids.shape[1]
        text, latents = generate(self.diff_model, input_ids, steps=128, gen_length=self.max_new_latents, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence')
        latents = latents[:, input_length:, :]
        text = text[:, input_length:]
        text = self.diff_tokenizer.decode(text[0], skip_special_tokens=True)
        print(text)
        return {
            "latents": latents,
            "text": text,
            "metadata": {
                "diff_id": self.diff_id,
                "max_new_latents": self.max_new_latents
            }
        }
        
    def generate_answer(self, user_prompt: str, latents=None, system_prompt=None, **kwargs) -> Dict:
        print(f"{user_prompt}\n{'='*50}")
        messages = []
        # Explicitly set empty system message to override tokenizer's default
        messages += [{"role": "system", "content": ""}]
        messages += [{"role": "user", "content": user_prompt}]
        prompt = self.llm_tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        print(f"[DEBUG] Prompt:\n{prompt}\n[DEBUG ENDDDDDD]")
        # Tokenize prompt
        tokenized = self.llm_tokenizer(
            prompt,
            return_tensors="pt",
        ).to("cuda")
        input_ids = tokenized["input_ids"]
        input_len = input_ids.shape[-1]
        # Build inputs_embeds by concatenating projected latents (if provided) before text embeddings
        input_embeds = self.llm_model.get_input_embeddings()(input_ids)
        attention_mask = torch.ones((input_embeds.shape[0], input_embeds.shape[1]), dtype=torch.long, device=input_embeds.device)
        if latents is not None:
            latents = latents.to(input_embeds.device).to(input_embeds.dtype)
            latents_proj = self.latents_projector(latents)
            input_embeds = torch.cat([latents_proj, input_embeds], dim=1)
            lat_mask = torch.ones((attention_mask.shape[0], latents_proj.shape[1]), dtype=torch.long, device=attention_mask.device)
            attention_mask = torch.cat([lat_mask, attention_mask], dim=1)
        with torch.no_grad():
            outputs = self.llm_model.generate(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.do_sample,
                pad_token_id=self.llm_tokenizer.eos_token_id,
            )
        # When using inputs_embeds, outputs contains only the generated token IDs
        # The input embeddings (latents + prompt) are NOT in the output sequence
        # So we decode from input_len onwards (the text prompt tokens are repeated in output)
        # Actually, generate() returns the full sequence including the prompt tokens
        # We need to skip only the original prompt tokens (not latents, as they have no token IDs)
        generated_text = self.llm_tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

        return {
            "text": generated_text.strip(),
            "metadata": {
                "llm_id": self.llm_id,
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "do_sample": self.do_sample
            }
        }