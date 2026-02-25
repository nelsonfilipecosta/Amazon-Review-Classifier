import os
import time
import wandb
import yaml
from f_data_prep import *
from f_models import *
from f_utils import *


### load parameters from config file
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

### initiate wandb
if cfg["wandb_bool"]:
    wandb.login()
    wandb.init(project = "Zendesk",
                name = cfg["architecture"],
                config = {
                    "Transformer": cfg["model"]["name"].split("/")[-1] if "/" in cfg["model"]["name"] else cfg["model"]["name"],
                    "Epochs": cfg["train"]["epochs"],
                    "Batch Size": cfg["train"]["batch_size"],
                    "Learning Rate": cfg["train"]["lr"],
                    "Dropout": cfg["model"]["dropout_rate"],
                    "Lora Rank": cfg["lora"]["r"] if cfg["model"]["lora_transformer"] else "None"
                    }
                )

### create dataloaders
train_loader = create_dataloader(
    path         = cfg["path"]["data_train"],
    model_name   = cfg["model"]["name"],
    batch_size   = cfg["train"]["batch_size"],
    # tiny_subset  = cfg["debug"]["tiny_subset"]
    )

validation_loader = create_dataloader(
    path         = cfg["path"]["data_validation"],
    model_name   = cfg["model"]["name"],
    batch_size   = cfg["train"]["batch_size"],
    # tiny_subset  = cfg["debug"]["tiny_subset"]
    )

test_loader = create_dataloader(
    path         = cfg["path"]["data_test"],
    model_name   = cfg["model"]["name"],
    batch_size   = cfg["train"]["batch_size"],
    # tiny_subset  = cfg["debug"]["tiny_subset"]
    )

if cfg["architecture"] == "sum_rev":
    ### load model
    model = Amazon_Review_Classifier_SumRev(
        model_name          = cfg["model"]["name"],
        dropout_rate        = cfg["model"]["dropout_rate"],
        freeze_transformer  = cfg["model"]["freeze_transformer"],
        lora_transformer    = cfg["model"]["lora_transformer"],
        lora_cfg            = cfg.get("lora")
        )

elif cfg["architecture"] == "sum_rev_rat":
    ### load model
    model = Amazon_Review_Classifier_SumRevRat(
        model_name          = cfg["model"]["name"],
        dropout_rate        = cfg["model"]["dropout_rate"],
        freeze_transformer  = cfg["model"]["freeze_transformer"],
        lora_transformer    = cfg["model"]["lora_transformer"],
        lora_cfg            = cfg.get("lora")
        )

elif cfg["architecture"] == "sum_rev_rat_revID":
    ### load model
    model = Amazon_Review_Classifier_SumRevRatRevID(
        model_name          = cfg["model"]["name"],
        number_of_reviewers = cfg["model"]["number_of_reviewers"],
        reviewer_dim        = cfg["model"]["reviewer_dim"],
        dropout_rate        = cfg["model"]["dropout_rate"],
        freeze_transformer  = cfg["model"]["freeze_transformer"],
        lora_transformer    = cfg["model"]["lora_transformer"],
        lora_cfg            = cfg.get("lora")
        )

### get trainable parameters in encoder after LoRA
if cfg["model"]["lora_transformer"]:
    model.pretrained_model.print_trainable_parameters()

### load loss function
loss_function = torch.nn.BCEWithLogitsLoss()

### load optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr = float(cfg["train"]["lr"])
    )

print("Starting training...")
start_time = time.time()

for epoch in range(cfg["train"]["epochs"]):

    # train model
    model_dict = train_model(
        architecture  = cfg["architecture"],
        model         = model,
        dataloader    = train_loader,
        epoch         = epoch,
        epochs        = cfg["train"]["epochs"],
        loss_function = loss_function,
        optimizer     = optimizer,
        scheduler     = None,
        wandb_bool    = cfg["wandb_bool"]
        )

    # evaluate model on validation set
    evaluate_model(
        architecture = cfg["architecture"],
        model        = model,
        dataloader   = validation_loader,
        mode         = "validation",
        epoch        = epoch,
        epochs       = cfg["train"]["epochs"],
        wandb_bool   = cfg["wandb_bool"]
        )

print(f"Total training time: {(time.time()-start_time)/60:.2f} minutes")

print("Starting evaluation...")
start_time = time.time()

# evaluate model on test set
evaluate_model(
    architecture = cfg["architecture"],
    model        = model,
    dataloader   = test_loader,
    mode         = "test",
    wandb_bool   = cfg["wandb_bool"]
    )

if cfg["wandb_bool"]:
    wandb.finish()

print(f"Total evaluation time: {(time.time()-start_time)/60:.2f} minutes")