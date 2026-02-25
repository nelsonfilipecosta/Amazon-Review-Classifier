import wandb
import torch
from torchmetrics.classification import BinaryF1Score, BinaryPrecision, BinaryRecall
from typing import Dict, Optional


def compute_metrics(predictions:torch.Tensor, labels:torch.Tensor, threshold:float=0.5) -> Dict[str,float]:
    "Compute binary classification metrics (F1-score, precision, recall) for a given threshold (threshold=0.5)."

    y_pred = predictions.detach()
    y_true = labels.detach().to(torch.int64)

    f1_score  = BinaryF1Score(threshold=threshold)(y_pred, y_true)
    precision = BinaryPrecision(threshold=threshold)(y_pred, y_true)
    recall    = BinaryRecall(threshold=threshold)(y_pred, y_true)

    return {"f1_score": f1_score.item(), "precision": precision.item(), "recall": recall.item()}


def train_model(architecture:str, model:torch.nn.Module, dataloader:torch.utils.data.DataLoader, epoch:int, epochs:int,
                loss_function:torch.nn.modules.loss._Loss, optimizer:torch.optim.Optimizer, scheduler:Optional[torch.optim.lr_scheduler._LRScheduler]=None,
                wandb_bool:bool=False) -> Dict[str,torch.Tensor]:
    "Training loop for an Amazon reviews classification model supporting multiple architectures: sum_rev, sum_rev_rat, sum_rev_rat_revID."

    model.train()

    for batch_idx, batch in enumerate(dataloader):

        if architecture == "sum_rev":
            ### forward pass
            model_output = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask']
                )

        elif architecture == "sum_rev_rat":
            ### forward pass
            model_output = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                ratings=batch['ratings']
                )

        elif architecture == "sum_rev_rat_revID":
            ### forward pass
            model_output = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                reviewer_idx=batch['reviewer_idx'],
                ratings=batch['ratings']
                )

        # ### sanity-check
        # print(model_output)
        # print(model_output.shape)
        # print(batch["labels"])
        # print(batch["labels"].shape)

        ### compute loss
        loss = loss_function(model_output, batch["labels"])

        ### backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        ### compute metrics (f1-score, precision and recall)
        metrics = compute_metrics(model_output, batch["labels"])

        ### print and log results every 10 batches
        if not batch_idx % 10:
            print(f"Epoch: {epoch+1:02d}/{epochs:02d} | Batch: {batch_idx:04d}/{len(dataloader):04d} | Loss: {loss:.4f} | "
                  f"F1-Score: {metrics['f1_score']:.4f} | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")

            ### log results to wandb
            if wandb_bool:
                wandb.log({
                    "Train Loss": loss,
                    "Train F1-Score": metrics['f1_score'],
                    "Train Precision": metrics['precision'],
                    "Train Recall": metrics['recall']
                    })
    
    return model.state_dict()


def evaluate_model(architecture:str, model:torch.nn.Module, dataloader:torch.utils.data.DataLoader, mode:str,
                   epoch:int=None, epochs:int=None, wandb_bool:bool=False) -> Dict[str,float]:
    "Evaluation loop for an Amazon reviews classification model supporting multiple architectures: sum_rev, sum_rev_rat, sum_rev_rat_revID."

    all_predictions = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for batch in dataloader:

            if architecture == "sum_rev":
                ### forward pass
                model_output = model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask']
                    )

            elif architecture == "sum_rev_rat":
                ### forward pass
                model_output = model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    ratings=batch['ratings']
                    )

            elif architecture == "sum_rev_rat_revID":
                ### forward pass
                model_output = model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    reviewer_idx=batch['reviewer_idx'],
                    ratings=batch['ratings']
                    )

            ### accumulate predictions and labels
            all_predictions.append(model_output) # list of 1D tensors [num_batches, batch_size]
            all_labels.append(batch["labels"])   # list of 1D tensors [num_batches, batch_size]

        ### convert lists of predictions and labels to single tensors
        all_predictions = torch.cat(all_predictions, dim=0) # 1D tensor [N]
        all_labels = torch.cat(all_labels, dim=0)           # 1D tensor [N]


        ### compute metrics (f1-score, precision and recall)
        metrics = compute_metrics(all_predictions, all_labels)

    ### print and log overall results
    if mode == "validation":
        print(f"Epoch: {epoch+1:02d}/{epochs:02d} | Validation Metrics | "
              f"F1-Score: {metrics['f1_score']:.4f} | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")
        if wandb_bool:
            wandb.log({
                "Validation F1-Score": metrics['f1_score'],
                "Validation Precision": metrics['precision'],
                "Validation Recall": metrics['recall']
                })
    elif mode == "test":
        print(f"Test Metrics | F1-Score: {metrics['f1_score']:.4f} | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")
        if wandb_bool:
            wandb.log({
                "Test F1-Score": metrics['f1_score'],
                "Test Precision": metrics['precision'],
                "Test Recall": metrics['recall']
                })

    return metrics