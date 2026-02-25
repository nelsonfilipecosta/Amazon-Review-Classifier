import torch
from transformers import AutoModel
from peft import LoraConfig, get_peft_model
from typing import Dict


class Amazon_Review_Classifier_SumRev(torch.nn.Module):
    "Binary classifier for Amazon reviews using a transformer encoder and a MLP head to process text reviews and summaries."

    def __init__(self, model_name:str, dropout_rate:float, freeze_transformer:bool, lora_transformer:bool, lora_cfg:Dict[str,any]) -> None:
        super().__init__()
        ### encoder layer for text embeddings
        self.pretrained_model = AutoModel.from_pretrained(model_name)
        hidden_text_dimension = self.pretrained_model.config.hidden_size
        ### apply LoRA to transformer
        if lora_transformer:
            peft_cfg = LoraConfig(
                r              = lora_cfg["r"],
                lora_alpha     = lora_cfg["lora_alpha"],
                target_modules = lora_cfg["target_modules"],
                lora_dropout   = lora_cfg.get("lora_dropout", 0.05)
            )
            self.pretrained_model = get_peft_model(self.pretrained_model, peft_cfg)
        ### sequential hidden layers
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_text_dimension, hidden_text_dimension),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_text_dimension, hidden_text_dimension//2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_text_dimension//2, 1)
        )
        ### freeze fine-tuning of the transformer (if not enough time)
        if freeze_transformer:
            for parameter in self.pretrained_model.parameters():
                parameter.requires_grad = False

    def forward(self, input_ids:torch.Tensor, attention_mask:torch.Tensor) -> torch.Tensor:
        ### pass features through their respective first layers
        llm_states = self.pretrained_model(input_ids=input_ids, attention_mask=attention_mask) # [batch_size]
        h_text = llm_states.last_hidden_state[:, 0] # CLS [batch_size, hidden_text_dimension]
        ### pass concatenated features through hidden layers
        logits = self.mlp(h_text).squeeze(-1)  # squeeze last dimension to match "labels" shape -> [batch_size]

        return logits


class Amazon_Review_Classifier_SumRevRat(torch.nn.Module):
    "Binary classifier for Amazon reviews using a transformer encoder and a MLP head to process text reviews, summaries and ratings."

    def __init__(self, model_name:str, dropout_rate:float, freeze_transformer:bool, lora_transformer:bool, lora_cfg:Dict[str,any]) -> None:
        super().__init__()
        ### encoder layer for text embeddings
        self.pretrained_model = AutoModel.from_pretrained(model_name)
        hidden_text_dimension = self.pretrained_model.config.hidden_size
        ### apply LoRA to transformer
        if lora_transformer:
            peft_cfg = LoraConfig(
                r              = lora_cfg["r"],
                lora_alpha     = lora_cfg["lora_alpha"],
                target_modules = lora_cfg["target_modules"],
                lora_dropout   = lora_cfg.get("lora_dropout", 0.05)
            )
            self.pretrained_model = get_peft_model(self.pretrained_model, peft_cfg)
        ### dimension of concatenated text representation + rating
        hidden_dimension = hidden_text_dimension + 1 # rating_dim = 1
        ### normalization layer for concatenated features
        self.norm = torch.nn.LayerNorm(hidden_dimension)
        ### sequential hidden layers
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_dimension, hidden_dimension//2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_dimension//2, 1)
        )
        ### freeze fine-tuning of the transformer (if not enough time)
        if freeze_transformer:
            for parameter in self.pretrained_model.parameters():
                parameter.requires_grad = False

    def forward(self, input_ids:torch.Tensor, attention_mask:torch.Tensor, ratings:torch.Tensor) -> torch.Tensor:
        ### pass features through their respective first layers
        llm_states = self.pretrained_model(input_ids=input_ids, attention_mask=attention_mask)
        h_text = llm_states.last_hidden_state[:, 0]         # CLS [batch_size, hidden_text_dimension]
        ratings = ratings.view(-1, 1).float()               # [batch_size, 1]
        ### concatenate processed features
        h = torch.cat([h_text, ratings], dim=1)             # [batch_size, hidden_dimension]
        ### normalize concatenated features
        h = self.norm(h)
        ### pass concatenated features through hidden layers
        logits = self.mlp(h).squeeze(-1)  # squeeze last dimension to match "labels" shape -> [batch_size]

        return logits


class Amazon_Review_Classifier_SumRevRatRevID(torch.nn.Module):
    "Binary classifier for Amazon reviews using a transformer encoder, an index encoder and a MLP head to process text reviews, summaries, ratings and reviewer indices."

    def __init__(self, model_name:str, number_of_reviewers:int, reviewer_dim:int, dropout_rate:float,
                 freeze_transformer:bool, lora_transformer:bool, lora_cfg:Dict[str,any]) -> None:
        super().__init__()
        ### encoder layer for text embeddings
        self.pretrained_model = AutoModel.from_pretrained(model_name)
        hidden_text_dimension = self.pretrained_model.config.hidden_size
        ### apply LoRA to transformer
        if lora_transformer:
            peft_cfg = LoraConfig(
                r              = lora_cfg["r"],
                lora_alpha     = lora_cfg["lora_alpha"],
                target_modules = lora_cfg["target_modules"],
                lora_dropout   = lora_cfg.get("lora_dropout", 0.05)
            )
            self.pretrained_model = get_peft_model(self.pretrained_model, peft_cfg)
        ### processing layer for reviewer indices
        self.reviewer_embedding = torch.nn.Embedding(number_of_reviewers+1, reviewer_dim) # +1 for unknown reviewers
        ### dimension of concatenated text representation + reviewer embeddings + rating
        hidden_dimension = hidden_text_dimension + reviewer_dim + 1 # rating_dim = 1
        ### normalization layer for concatenated features
        self.norm = torch.nn.LayerNorm(hidden_dimension)
        ### sequential hidden layers
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_dimension, hidden_dimension),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_dimension, hidden_dimension//2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_dimension//2, 1)
        )
        ### freeze fine-tuning of the transformer (if not enough time)
        if freeze_transformer:
            for parameter in self.pretrained_model.parameters():
                parameter.requires_grad = False

    def forward(self, input_ids:torch.Tensor, attention_mask:torch.Tensor, reviewer_idx:torch.Tensor, ratings:torch.Tensor) -> torch.Tensor:
        ### pass features through their respective first layers
        llm_states = self.pretrained_model(input_ids=input_ids, attention_mask=attention_mask)
        h_text = llm_states.last_hidden_state[:, 0]         # CLS [batch_size, hidden_text_dimension]
        h_reviewer = self.reviewer_embedding(reviewer_idx)  # [batch_size, reviewer_dim]
        ratings = ratings.view(-1, 1).float()               # [batch_size, 1]
        ### concatenate processed features
        h = torch.cat([h_text, h_reviewer, ratings], dim=1) # [batch_size, hidden_dimension]
        ### normalize concatenated features
        h = self.norm(h)
        ### pass concatenated features through hidden layers
        logits = self.mlp(h).squeeze(-1)  # squeeze last dimension to match "labels" shape -> [batch_size]

        return logits