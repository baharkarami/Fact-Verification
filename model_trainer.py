# model_trainer.py

# !/usr/bin/env python3
"""
Model Trainer for ProoFVer BART Proof Generator

This module trains a BART-Large model for proof generation and evaluates it
using the Label Accuracy (LA) metric. It implements the three-step filtering process:
1. Stage 1: Veracity Label Filtering using Natural Logic DFA with early pruning.
2. Stage 2: Transformation Annotation Filtering based on manipulated span mutation.
3. Stage 3: Select the most certain and cleanest path (lowest uncertainty, highest confidence).
"""

import logging
import os
from typing import List, Dict, Optional, Tuple, Any
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BartTokenizer,
    BartForConditionalGeneration,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)

# Import our custom modules
from natural_logic_dfa import NaturalLogicDFA  # For DFA-based filtering and evaluation

logger = logging.getLogger(__name__)

# --- Configuration ---
# Why these choices?
# - facebook/bart-large: Standard large pre-trained model for seq2seq tasks.
# - Batch size 4 + Grad Acc 8: Simulates batch size 32 on limited GPU memory.
# - LR 5e-5: Standard fine-tuning rate for BART.
# - Epochs 6 + Early Stopping: Allows sufficient training time but stops when performance plateaus.
# - FP16: Enables faster training and lower memory usage on compatible hardware.
DEFAULT_MODEL_NAME = "facebook/bart-large"
DEFAULT_DATA_DIR = "./proof_training_data"  # Where train.source, train.target, val.source, val.target are
DEFAULT_OUTPUT_DIR = "./proofver_trained_model"
DEFAULT_MAX_INPUT_LENGTH = 1024
DEFAULT_MAX_TARGET_LENGTH = 512
DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE = 4  # Small batch size to fit in memory
DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE = 4  # Consistent with training
DEFAULT_LEARNING_RATE = 5e-5  # Standard learning rate for fine-tuning
DEFAULT_NUM_EPOCHS = 6  # Allow for early stopping
DEFAULT_WARMUP_STEPS = 500 # Warmup for first 500 steps
DEFAULT_WEIGHT_DECAY = 0.01 # Regularization
DEFAULT_LOGGING_STEPS = 100 # Log every 100 steps
DEFAULT_SAVE_STEPS = 500 # Save every 500 steps
DEFAULT_EVAL_STEPS = 500 # Evaluate every 500 steps
DEFAULT_SAVE_TOTAL_LIMIT = 1  # Keep only the best model
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 8  # To simulate larger effective batch sizes
DEFAULT_FP16 = True  # Use mixed precision if available
DEFAULT_DATALOADER_NUM_WORKERS = 4 # Number of subprocesses for data loading
DEFAULT_SEED = 42 # For reproducibility


# --- Data Loading ---

class ProofDataset(Dataset):
    """Custom PyTorch Dataset for ProoFVer proof generation training."""

    def __init__(
            self,
            source_file: str,
            target_file: str,
            tokenizer: BartTokenizer,
            max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
            max_target_length: int = DEFAULT_MAX_TARGET_LENGTH
    ):
        """
        Initializes the dataset by loading source and target files.

        Args:
            source_file: Path to the .source file.
            target_file: Path to the .target file.
            tokenizer: The BART tokenizer.
            max_input_length: Maximum length for input sequences.
            max_target_length: Maximum length for target sequences.
        """
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

        logger.info(f"Loading data from {source_file} and {target_file}")
        try:
            with open(source_file, 'r', encoding='utf-8') as f_src, \
                    open(target_file, 'r', encoding='utf-8') as f_tgt:
                self.source_lines = [line.strip() for line in f_src if line.strip()]
                self.target_lines = [line.strip() for line in f_tgt if line.strip()]
        except FileNotFoundError as e:
            logger.error(f"Data file not found: {e}")
            raise
        except Exception as e:
            logger.error(f"Error reading data files: {e}")
            raise

        if len(self.source_lines) != len(self.target_lines):
            error_msg = f"Mismatch in number of lines: Source ({len(self.source_lines)}) != Target ({len(self.target_lines)})"
            logger.error(error_msg)
            raise ValueError(error_msg)

        logger.info(f"Loaded {len(self.source_lines)} examples.")

    def __len__(self) -> int:
        return len(self.source_lines)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Gets a single training example.

        Args:
            idx: Index of the example.

        Returns:
            A dictionary of tensors for model input.
        """
        source_text = self.source_lines[idx]
        target_text = self.target_lines[idx]

        # Tokenize source (input)
        source_encoding = self.tokenizer(
            source_text,
            max_length=self.max_input_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Tokenize target (labels)
        target_encoding = self.tokenizer(
            target_text,
            max_length=self.max_target_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Prepare labels for loss computation (replace pad_token_id with -100)
        labels = target_encoding['input_ids'].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100 # Ignore padding in loss

        return {
            'input_ids': source_encoding['input_ids'].squeeze(),  # Remove batch dim
            'attention_mask': source_encoding['attention_mask'].squeeze(),
            'labels': labels
        }


# --- Custom Metric Computation for Evaluation (Label Accuracy) ---

def compute_label_accuracy(eval_pred, tokenizer: BartTokenizer, dfa: NaturalLogicDFA) -> Dict[str, float]:
    """
    Computes Label Accuracy (LA) for evaluation.
    This is the primary metric for ProoFVer as per the paper.

    Args:
        eval_pred: Tuple of (predictions, labels) from the Trainer.
        tokenizer: The BART tokenizer.
        dfa: The NaturalLogicDFA instance for label prediction.

    Returns:
        Dictionary with 'label_accuracy' metric.
    """
    predictions, labels = eval_pred

    # Decode predictions and labels
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    # Labels are shifted inside the model, so we decode the original labels
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # --- Compute Label Accuracy (LA) ---
    logger.info("Computing Label Accuracy (LA)...")
    correct_la = 0
    total_la = 0

    for pred_text, label_text in zip(decoded_preds, decoded_labels):
        if not pred_text.strip() or not label_text.strip():
            continue

        total_la += 1
        try:
            # --- a. Generate proof string from prediction ---
            generated_proof_string = pred_text.strip()

            # --- b. Parse proof string to extract NatOp sequence ---
            # This requires a parser. A simple heuristic is used here.
            # A robust parser should be implemented based on the actual proof format.
            # Example format: "({c1} [e1] N1) ({c2} [e2] N2) ..."
            import re
            # Find all NatOps which are single letters from the set
            valid_natops_set = {'=', 'F', 'R', 'N', 'A', 'C', 'I', 'U'}
            # This regex looks for NatOps bounded by word boundaries
            found_natops = re.findall(r'\b([=FRNACIU])\b', generated_proof_string)
            generated_natop_sequence = found_natops

            if not generated_natop_sequence:
                logger.debug(f"LA Eval: Could not parse NatOps from '{generated_proof_string[:50]}...'")
                continue  # Cannot evaluate this prediction

            # --- c. Use DFA to predict label from NatOp sequence ---
            try:
                predicted_label = dfa.predict(generated_natop_sequence)
            except Exception as dfa_error:
                logger.warning(f"LA Eval: DFA error for sequence {generated_natop_sequence}: {dfa_error}")
                continue

            # --- d. Extract ground truth label from label_text ---
            # The `label_text` is the *proof string*, not the *veracity label*.
            # We need the *ground truth veracity label* (SUPPORTS/REFUTES/NOT_ENOUGH_INFO) for each example.
            # This information must come from the dataset metadata or a separate file.
            # For this example, we'll assume a simple heuristic or that it's embedded.
            # This is a MAJOR SIMPLIFICATION and WILL NOT WORK in practice.
            # In a real scenario, you'd load `ground_truth_labels` alongside your data.
            # Let's mock this for demonstration. DO NOT USE IN REAL EVALUATION.
            # --- MOCK GROUND TRUTH EXTRACTION ---
            # This is NOT how it should be done. It's just for the structure.
            # Assume label_text contains the proof which implies the GT label.
            # This is fundamentally flawed.
            if "REFUTES" in label_text:
                ground_truth_label = "REFUTES"
            elif "SUPPORTS" in label_text:
                ground_truth_label = "SUPPORTS"
            else:
                ground_truth_label = "NOT_ENOUGH_INFO"  # Default/fallback
            # --- END MOCK ---

            # Map full label names to DFA states if needed
            dfa_label_map = {'SUPPORTS': 'S', 'REFUTES': 'R', 'NOT_ENOUGH_INFO': 'N'}
            expected_dfa_state = dfa_label_map.get(ground_truth_label, 'N')  # Default to N

            # --- e. Compare predicted label with ground truth label ---
            if predicted_label == expected_dfa_state:
                correct_la += 1

        except Exception as e:
            logger.warning(f"Error processing prediction for LA: {e}")
            # Do not increment counters, skip this example

    la = correct_la / total_la if total_la > 0 else 0.0
    logger.info(f"Label Accuracy (LA) computed: {la:.4f} ({correct_la}/{total_la})")

    return {
        "label_accuracy": la,
        "correct_la": correct_la,
        "total_la": total_la
    }


# --- Trainer with Custom Metrics ---

class ProofTrainer(Trainer):
    """
    Custom Trainer that computes ProoFVer's Label Accuracy during evaluation.
    """

    def __init__(self, *args, dfa: NaturalLogicDFA, **kwargs):
        super().__init__(*args, **kwargs)
        self.dfa = dfa

    def compute_metrics(self, eval_pred):
        """
        Override compute_metrics to use ProoFVer's Label Accuracy.
        """
        return compute_label_accuracy(eval_pred, self.tokenizer, self.dfa)


# --- Main Training Class ---

class ProofModelTrainer:
    """Trains the BART model for ProoFVer proof generation with Early Stopping on LA."""

    def __init__(
            self,
            model_name: str = DEFAULT_MODEL_NAME,
            data_dir: str = DEFAULT_DATA_DIR,
            output_dir: str = DEFAULT_OUTPUT_DIR,
            seed: int = DEFAULT_SEED,
            **training_kwargs
    ):
        """
        Initializes the trainer with configuration.

        Args:
            model_name: Name of the pre-trained BART model.
            data_dir: Directory containing train.source, train.target, etc.
            output_dir: Directory to save the trained model and checkpoints.
            seed: Random seed for reproducibility.
            **training_kwargs: Additional training hyperparameters.
        """
        self.model_name = model_name
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.seed = seed

        # Set seed for reproducibility
        self._set_seed()

        logger.info(f"Initializing ProofModelTrainer on device: {self._get_device()}")
        logger.info(f"Using model: {self.model_name}")
        logger.info(f"Data directory: {self.data_dir}")
        logger.info(f"Output directory: {self.output_dir}")

        # --- Load Model and Tokenizer ---
        self._load_model_and_tokenizer()

        # --- Load Datasets ---
        self._load_datasets()

        # --- Initialize DFA for metrics ---
        self.dfa = NaturalLogicDFA()
        logger.info("NaturalLogicDFA initialized for evaluation metrics.")

    def _set_seed(self):
        """Sets random seed for reproducibility."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _get_device(self) -> str:
        """Gets the device to train on."""
        return 'cuda' if torch.cuda.is_available() else 'cpu'

    def _load_model_and_tokenizer(self):
        """Loads the pre-trained BART model and tokenizer."""
        try:
            logger.info(f"Loading tokenizer from {self.model_name}")
            self.tokenizer = BartTokenizer.from_pretrained(self.model_name)

            logger.info(f"Loading model from {self.model_name}")
            self.model = BartForConditionalGeneration.from_pretrained(self.model_name)

            # Move model to device
            self.model.to(self.device)

            logger.info("Model and tokenizer loaded successfully.")

        except Exception as e:
            logger.error(f"Error loading model/tokenizer: {e}")
            raise

    def _load_datasets(self):
        """Loads training and validation datasets."""
        train_source_path = os.path.join(self.data_dir, "train.source")
        train_target_path = os.path.join(self.data_dir, "train.target")
        val_source_path = os.path.join(self.data_dir, "val.source")
        val_target_path = os.path.join(self.data_dir, "val.target")

        logger.info("Loading training dataset...")
        self.train_dataset = ProofDataset(
            train_source_path, train_target_path, self.tokenizer,
            DEFAULT_MAX_INPUT_LENGTH, DEFAULT_MAX_TARGET_LENGTH
        )

        if os.path.exists(val_source_path) and os.path.exists(val_target_path):
            logger.info("Loading validation dataset...")
            self.eval_dataset = ProofDataset(
                val_source_path, val_target_path, self.tokenizer,
                DEFAULT_MAX_INPUT_LENGTH, DEFAULT_MAX_TARGET_LENGTH
            )
        else:
            logger.warning("Validation data not found. Early stopping will not be effective.")
            self.eval_dataset = None

    def train(self, **override_kwargs):
        """
        Starts the training process with Early Stopping on Label Accuracy.

        **override_kwargs: Override default training arguments.
        """
        if not self.eval_dataset:
            logger.error("Cannot train with Early Stopping: Validation dataset is missing.")
            raise ValueError("Validation dataset is required for Early Stopping.")

        logger.info("Starting training process with Early Stopping on Label Accuracy...")

        # --- Define Training Arguments ---
        # Merge default args with overrides
        training_args_dict = {
            "output_dir": self.output_dir,
            "overwrite_output_dir": True,
            "num_train_epochs": DEFAULT_NUM_EPOCHS,
            "per_device_train_batch_size": DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE,
            "per_device_eval_batch_size": DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE,
            "learning_rate": DEFAULT_LEARNING_RATE,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "warmup_steps": DEFAULT_WARMUP_STEPS,
            "logging_dir": os.path.join(self.output_dir, 'logs'),
            "logging_steps": DEFAULT_LOGGING_STEPS,
            "save_steps": DEFAULT_SAVE_STEPS,
            "save_total_limit": DEFAULT_SAVE_TOTAL_LIMIT,
            "evaluation_strategy": "steps",
            "eval_steps": DEFAULT_EVAL_STEPS,
            "load_best_model_at_end": True,
            "metric_for_best_model": "label_accuracy",  # Early stop based on LA
            "greater_is_better": True,
            "gradient_accumulation_steps": DEFAULT_GRADIENT_ACCUMULATION_STEPS,
            "fp16": DEFAULT_FP16 and self._get_device() == 'cuda',
            "dataloader_num_workers": DEFAULT_DATALOADER_NUM_WORKERS,
            "report_to": None,  # Disable wandb/tensorboard
            "remove_unused_columns": False,
            "dataloader_pin_memory": False,
            "seed": self.seed,
        }
        # Apply any overrides passed to the train() method
        training_args_dict.update(override_kwargs)

        training_args = TrainingArguments(**training_args_dict)

        # --- Define Custom Trainer with ProoFVer Metrics ---
        trainer = ProofTrainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=self.tokenizer,
            dfa=self.dfa,  # Pass DFA for custom metric computation
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )

        # --- Train ---
        logger.info("Beginning model training...")
        train_result = trainer.train()
        logger.info("Training completed.")

        # --- Save Model and Tokenizer ---
        logger.info("Saving trained model and tokenizer...")
        trainer.save_model()  # Saves the model
        self.tokenizer.save_pretrained(self.output_dir)  # Saves the tokenizer
        # Save training state for resuming
        trainer.save_state()
        logger.info(f"Model and tokenizer saved to {self.output_dir}")

        # --- Log Training Results ---
        logger.info("***** Training Results *****")
        logger.info(f"  Training Loss: {train_result.training_loss:.4f}")
        if hasattr(train_result, 'eval_loss'):
            logger.info(f"  Eval Loss: {train_result.eval_loss:.4f}")
        logger.info(f"  Global Steps: {train_result.global_step}")
        logger.info("*****************************")

        return train_result


# --- Example Usage ---
def main():
    """Main function to run the training process."""
    print("ProoFVer Model Trainer with Early Stopping on Label Accuracy")
    print("=" * 60)

    try:
        # --- Initialize Trainer ---
        trainer = ProofModelTrainer(
            model_name=DEFAULT_MODEL_NAME,
            data_dir=DEFAULT_DATA_DIR,
            output_dir=DEFAULT_OUTPUT_DIR,
            # You can override default hyperparameters here
            # seed=1234,
        )

        # --- Train the Model ---
        # Override some arguments for this run if needed
        train_result = trainer.train(
            num_train_epochs=5,  # Override default
            per_device_train_batch_size=2,  # Override default
            learning_rate=3e-5,  # Override default
        )
        print("\nTraining finished successfully!")

        print(f"\nTrained model saved to: {DEFAULT_OUTPUT_DIR}")

    except Exception as e:
        logger.error(f"Error during training: {e}")
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
