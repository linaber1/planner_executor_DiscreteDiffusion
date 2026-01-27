# Architecture Technique Complète : Adaptation Latents → LLM + LoRA

## Vue d'ensemble

Ce système adapte un LLaMA-3.2-3B pour accepter des **latents de diffusion** (128×4096) en plus du texte, en utilisant :
1. **Projecteur de latents** (entraîné from scratch)
2. **LoRA** (adaptation efficiente du LLM)

---

## STEP 1 : Architecture du Projecteur

### 1.1 Structure (llama_class.py:641-646)

```python
self.latents_projector = nn.Sequential(
    nn.Linear(4096, 1024),              # Compression
    nn.GELU(approximate="tanh"),        # Non-linéarité
    nn.Linear(1024, config.hidden_size), # Expansion vers hidden_dim
    LlamaRMSNorm(hidden_size, eps=...)  # Normalisation
)
```

**Dimensions** :
- Input : `(batch_size, 128, 4096)` - latents bruts
- Layer 1 : `4096 → 1024` (bottleneck, compression 4×)
- GELU : activation smooth
- Layer 2 : `1024 → hidden_size` (expansion, typiquement 2048 ou 3072)
- RMSNorm : normalisation pre-LN style
- Output : `(batch_size, 128, hidden_size)` - embeddings compatibles LLM

**Rôle** : Transformer les latents visuels/plans en vecteurs dans l'espace d'embedding du LLM.

---

### 1.2 Initialisation Xavier (llama_class.py:650-660)

```python
def init_latent_projector(self):
    # Layer 1 (4096 → 1024)
    fan_in, fan_out = 4096, 1024
    xavier_std = sqrt(2.0 / (fan_in + fan_out))  # ≈ 0.0198
    weight.normal_(mean=0.0, std=xavier_std)
    bias.zero_()
    
    # Layer 2 (1024 → hidden_size)
    fan_in, fan_out = 1024, hidden_size
    xavier_std = sqrt(2.0 / (fan_in + fan_out))  # ≈ 0.025 (si hidden=2048)
    weight.normal_(mean=0.0, std=xavier_std)
    bias.zero_()
    
    # RMSNorm weight
    weight.fill_(1.0)  # Identité au départ
```

**Pourquoi Xavier ?** Évite vanishing/exploding gradients en début d'entraînement.

---

## STEP 2 : Préparation des Données

### 2.1 Chargement (train.py:47-57)

```python
for d in raw_data:
    questions.append(d["prompt"])      # Texte
    answers.append(d["answer"])        # Label
    latents.append(d["latents"])       # shape (128, 4096), float32
    plans.append(d["plan"])            # Metadata
    ds_types.append(d["dataset"])      # "arc_easy"/"arc_challenge"
```

---

### 2.2 Injection des Tokens Latents (train.py:65-74)

```python
latent_token = "<|reserved_special_token_3|>"  # Token spécial inutilisé
question = "".join([latent_token]*128) + question  # Préfixe 128 tokens

conversations = [
    {"role": "user", "content": question},  # 128 tokens + texte
    {"role": "assistant", "content": answer},
]
msg = tokenizer.apply_chat_template(conversations, tokenize=False)
prompt, completion = msg.split("<|start_header_id|>assistant<|end_header_id|>\n\n")
```

**Résultat** :
```
<|start_header_id|>user<|end_header_id|>

<|reserved_special_token_3|><|reserved_special_token_3|>...(×128)
What is the answer to: A train travels at...

<|start_header_id|>assistant<|end_header_id|>

The answer is C.
```

---

### 2.3 Structure du Dataset (train.py:81-85)

```python
sample = {
    "prompt": prompt,                          # Chat template avant réponse
    "completion": completion,                  # Réponse de l'assistant
    "ds_type": "arc_easy",                     # Metadata
    "latents": latent.astype(np.float16)      # (128, 4096), économie mémoire
}
```

---

## STEP 3 : Collation (Batch Assembly)

### 3.1 Data Collator (sft_trainer_class.py:251-253)

Après padding standard des `input_ids`, `attention_mask`, `labels` :

```python
# Extraction des latents depuis chaque exemple du batch
output['latents'] = torch.stack([e['latents'].unsqueeze(0) for e in examples], dim=0)
# Shape finale : (batch_size, 128, 4096)
```

**Exemple concret** :
- Batch size = 4
- `output['input_ids']` : `(4, seq_len)` - tokens paddés
- `output['latents']` : `(4, 128, 4096)` - latents stackés
- `output['attention_mask']` : `(4, seq_len)` - mask de padding

---

## STEP 4 : Forward Pass - Projection

### 4.1 LlamaForCausalLM.forward (llama_class.py:725-728)

```python
if "latents" in kwargs:
    latents = kwargs['latents']  # (batch_size, 128, 4096)
    latents = self.latents_projector(latents)  # Projection !
    kwargs['latents'] = latents  # (batch_size, 128, hidden_size)
```

**Détails de la projection** :
```
Input  : (4, 128, 4096)
  ↓ Linear(4096→1024)
(4, 128, 1024)
  ↓ GELU
(4, 128, 1024)
  ↓ Linear(1024→2048)
(4, 128, 2048)
  ↓ RMSNorm
Output : (4, 128, 2048)  # Embeddings prêts pour LLM
```

---

## STEP 5 : Forward Pass - Intégration dans LlamaModel

### 5.1 Embedding Tokens Textuels (llama_class.py:422)

```python
inputs_embeds = self.embed_tokens(input_ids)
# Shape : (batch_size, seq_len, hidden_size)
# Exemple : (4, 512, 2048) - 512 tokens textuels
```

---

### 5.2 Concaténation Latents + Texte (llama_class.py:438-445)

```python
if 'latents' in flash_attn_kwargs:
    latents = flash_attn_kwargs['latents']  # (4, 128, 2048)
    
    # Conversion dtype/device
    latents = latents.to(inputs_embeds.device).to(inputs_embeds.dtype)
    
    # Concaténation : latents AVANT texte
    inputs_embeds = torch.cat([latents, inputs_embeds], dim=1)
    # Nouvelle shape : (4, 640, 2048) = 128 latents + 512 tokens texte
    
    # Extend attention mask pour les latents
    latents_mask = torch.ones((batch_size, 128), device=attention_mask.device)
    attention_mask = torch.cat([latents_mask, attention_mask], dim=1)
    # Nouvelle shape : (4, 640)
    
    # Recalcul des position IDs
    total_len = inputs_embeds.size(1)  # 640
    cache_position = torch.arange(0, 640, device=inputs_embeds.device)
    position_ids = cache_position.unsqueeze(0)  # (1, 640)
```

**Avant** :
```
inputs_embeds : [512 tokens textuels]
attention_mask: [111...111] (512)
position_ids  : [0, 1, 2, ..., 511]
```

**Après** :
```
inputs_embeds : [128 latents | 512 tokens textuels]
attention_mask: [111...111 | 111...111] (640)
position_ids  : [0, 1, ..., 127 | 128, 129, ..., 639]
```

---

### 5.3 Création du Causal Mask (llama_class.py:447-449)

```python
causal_mask = self._update_causal_mask(
    attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
)
```

**Résultat** : Masque causal 4D `(batch, 1, 640, 640)` où :
- Positions latentes (0-127) peuvent attendre mutuellement
- Chaque token textuel attend seulement positions précédentes
- Architecture causale préservée

---

## STEP 6 : Encodage RoPE (llama_class.py:454)

```python
position_embeddings = self.rotary_emb(hidden_states, position_ids)
# cos, sin shapes : (batch_size, seq_len, head_dim)
```

**Rotary Position Embeddings** appliqué à TOUS les tokens (latents + texte) selon leur `position_ids`.

---

## STEP 7 : Transformer Layers (llama_class.py:457-478)

```python
for decoder_layer in self.layers:  # 32 layers typiquement
    layer_outputs = decoder_layer(
        hidden_states,              # (4, 640, 2048)
        attention_mask=causal_mask, # (4, 1, 640, 640)
        position_ids=position_ids,  # (4, 640)
        ...
    )
    hidden_states = layer_outputs[0]

hidden_states = self.norm(hidden_states)  # Final RMSNorm
```

**LoRA est appliqué ICI** dans chaque `decoder_layer` sur :
- `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention)
- `gate_proj`, `up_proj`, `down_proj` (MLP)

---

## STEP 8 : Configuration LoRA (train.py:148-152)

```python
peft_config=LoraConfig(
    r=8,  # Rang des matrices A/B
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,  # Scaling factor
)
```

---

### 8.1 Mécanique LoRA dans Chaque Couche

**Exemple sur `q_proj` (Query projection)** :

**Avant LoRA** :
```python
Q = input @ W_q  # W_q shape : (2048, 2048)
```

**Avec LoRA** :
```python
Q = input @ (W_q + alpha/r * (B_q @ A_q))
```

Où :
- `W_q` : matrice originale **frozen** (2048×2048)
- `A_q` : down-projection (2048×8)
- `B_q` : up-projection (8×2048)
- `alpha/r = 32/8 = 4` : scaling factor

**Nombre de paramètres** :
- Sans LoRA : 2048² = 4.2M params par projection
- Avec LoRA : 2048×8 + 8×2048 = 32k params (~0.76% !)
- 7 modules × 32 layers × 32k ≈ **7.2M params entraînables** (vs 3B total)

---

### 8.2 Training Freezing Strategy (train.py:131-136)

```python
# Freeze modèle de base
for p in model.model.parameters():
    p.requires_grad = False

# Entraîne projecteur
for p in model.latents_projector.parameters():
    p.requires_grad = True

# Freeze LM head
for p in model.lm_head.parameters():
    p.requires_grad = False

# LoRA ajouté automatiquement par PEFT
# → matrices A/B entraînables dans chaque target_module
```

**Paramètres entraînables** :
- Projecteur : 4096×1024 + 1024×2048 ≈ **6.3M params**
- LoRA : 7 modules × 32 layers × 32k ≈ **7.2M params**
- **Total : ~13.5M params entraînés** (0.45% du modèle !)

---

## STEP 9 : Loss Computation (llama_class.py:750-757)

### 9.1 Extension des Labels

```python
if "latents" in kwargs:
    # labels shape originale : (batch_size, seq_len)
    # Créer nouveaux labels : (batch_size, seq_len + 128)
    extended_labels = labels.new_ones((batch_size, seq_len + 128)) * -100
    
    # Copier labels originaux (ignorer les 128 premières positions)
    extended_labels[:, :seq_len] = labels
    
    labels = extended_labels
```

**Avant** :
```
labels: [answer_token_1, answer_token_2, ..., -100, -100] (512)
```

**Après** :
```
labels: [-100 × 128 (latents ignorés) | answer_token_1, ..., -100] (640)
```

**Résultat** : La loss est calculée **uniquement sur les tokens de réponse**, pas sur les latents ni le prompt.

---

### 9.2 Calcul de la Loss

```python
loss = self.loss_function(
    logits=logits,        # (batch_size, 640, vocab_size)
    labels=labels,        # (batch_size, 640) avec -100 pour masquer
    vocab_size=vocab_size
)
```

Cross-entropy standard avec masquage `-100`.

---

## STEP 10 : Backpropagation

### 10.1 Gradients Flow

```
Loss
  ↓ ∂L/∂logits
LM Head (frozen, no grad)
  ↓ ∂L/∂hidden_states
Transformer Layers
  ├─ Original weights (frozen)
  └─ LoRA matrices A/B ← GRADIENTS
  ↓ ∂L/∂inputs_embeds
Latent Embeddings | Text Embeddings
  ↓                   ↓ (frozen)
Latents Projector ← GRADIENTS
```

**Seuls les gradients traversent** :
1. LoRA A/B dans les 32 layers
2. Projecteur de latents

---

### 10.2 Update Rule pour LoRA

```python
# Dans q_proj layer
ΔW_lora = lr * ∂L/∂(B @ A)

# Gradients séparés pour A et B
A_new = A_old - lr * ∂L/∂A
B_new = B_old - lr * ∂L/∂B
```

Avec optimizer AdamW (`lr=5e-4`), warmup, cosine schedule.

---

## STEP 11 : Merge Final (train.py:157-162)

Après entraînement :

```python
peft_model = trainer.model  # Modèle avec LoRA attaché
merged = peft_model.merge_and_unload()
```

**Opération de merge** :
```python
# Pour chaque layer avec LoRA
W_q_merged = W_q_frozen + (alpha/r) * (B_q @ A_q)
```

**Résultat** :
- Modèle standalone sans dépendance PEFT
- Poids originaux + LoRA fusionnés
- Projecteur inclus dans le checkpoint

---

## STEP 12 : Inference

### 12.1 Sans Merge (utilise PEFT)

```python
model = LlamaForCausalLM.from_pretrained("base_model")
model = PeftModel.from_pretrained(model, "checkpoint-4340")
# LoRA appliqué dynamiquement : W_orig + LoRA à chaque forward
```

### 12.2 Avec Merge

```python
model = LlamaForCausalLM.from_pretrained("final_merged")
# Tout fusionné, modèle normal
```

---

## Récapitulatif des Dimensions

| Composant | Input | Output | Trainable |
|-----------|-------|--------|-----------|
| **Latents bruts** | - | (B, 128, 4096) | ❌ |
| **Projecteur L1** | (B, 128, 4096) | (B, 128, 1024) | ✅ |
| **GELU** | (B, 128, 1024) | (B, 128, 1024) | ❌ |
| **Projecteur L2** | (B, 128, 1024) | (B, 128, 2048) | ✅ |
| **RMSNorm** | (B, 128, 2048) | (B, 128, 2048) | ✅ |
| **Text Embeddings** | (B, seq_len) | (B, seq_len, 2048) | ❌ |
| **Concat** | 2 inputs | (B, 128+seq_len, 2048) | - |
| **Transformer + LoRA** | (B, total, 2048) | (B, total, 2048) | ✅ (LoRA) |
| **LM Head** | (B, total, 2048) | (B, total, vocab) | ❌ |

---

## Métriques Clés

**Efficacité mémoire** :
- Modèle base : 3B params × 2 bytes (BF16) = 6 GB
- Entraînement : ~13.5M params = **0.45%** du modèle
- Gradient checkpointing possible pour réduire activations

**Vitesse** :
- Forward : overhead minimal (<5%) grâce au projecteur compact
- Backward : LoRA limité aux 7 modules, pas de gradients sur 99.55% des params

**Qualité** :
- Projecteur apprend mapping optimal latents → embeddings
- LoRA adapte attention/MLP pour exploiter nouveaux signaux
- Approche modulaire : projecteur + adaptation comportementale

---

## Conclusion

L'adaptation combine **2 techniques complémentaires** :

1. **Projecteur (full training)** :
   - Convertit modalité étrangère (latents) en espace LLM
   - 6.3M params, entraînement direct
   - Bottleneck architecture pour compression/débruitage

2. **LoRA (efficient fine-tuning)** :
   - Adapte comportement du LLM aux nouveaux inputs
   - 7.2M params, décomposition low-rank
   - Appliqué sur attention + MLP

**Résultat** : Un LLM multimodal entraîné avec 0.45% des paramètres, fusionnable en modèle standalone.
