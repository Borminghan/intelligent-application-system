import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    LinearLR, CosineAnnealingLR, OneCycleLR, 
    SequentialLR, CosineAnnealingWarmRestarts
)
from transformers import (
    AutoTokenizer, AutoConfig,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from tqdm import tqdm

# 导入自定义模块
from model import (FocalLoss, LabelSmoothingLoss,get_model)
from utils import (
    ContractNLIDataset, ClauseDataset, create_dataloader,
    MetricsCalculator, CacheManager,
    set_seed, get_device, count_parameters,
    save_checkpoint, load_checkpoint, setup_logging,
    LABEL_MAP, LABEL_MAP_REVERSE, NDA_HYPOTHESES
)

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

logger = logging.getLogger(__name__)


class Trainer:
    """模型训练器"""
    
    def __init__(self, args):
        self.args = args
        self.device = get_device() if args.device == 'auto' else torch.device(args.device)
        
        # 设置随机种子
        set_seed(args.seed)
        
        # 创建输出目录
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志
        setup_logging(
            log_file=str(self.output_dir / 'training.log'),
            level=logging.DEBUG if args.debug else logging.INFO
        )
        
        # 初始化tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        
        # 初始化模型
        self.model = self._init_model()
        self.model.to(self.device)
        
        logger.info(f"Model parameters: {count_parameters(self.model):,}")
        logger.info(f"Using device: {self.device}")
        
        # 初始化数据集
        self.train_dataset, self.eval_dataset, self.test_dataset = self._init_datasets()
        
        # 初始化优化器和调度器
        self.optimizer, self.scheduler = self._init_optimizer()
        
        # 初始化损失函数
        self.criterion = self._init_criterion()
        
        # 初始化实验跟踪
        self.writer = self._init_tracking()
        
        # 训练状态
        self.global_step = 0
        self.best_metric = 0.0
        self.patience_counter = 0
        
        # 缓存管理
        self.cache = CacheManager(cache_dir=str(self.output_dir / '.cache'))
    
    def _init_model(self):
        """初始化模型"""
        args = self.args
        
        model = get_model(
            model_type=args.model_type,
            model_name=args.model_name,
            num_labels=args.num_labels,
            num_nli_labels=args.num_labels,
            num_clause_types=args.num_clause_types,
            num_risk_types=args.num_risk_types,
            freeze_bert_layers=args.freeze_layers
        )
        
        # 加载预训练权重
        if args.pretrained_path and os.path.exists(args.pretrained_path):
            logger.info(f"Loading pretrained weights from {args.pretrained_path}")
            state_dict = torch.load(args.pretrained_path, map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
        
        # 多GPU训练
        if args.n_gpu > 1:
            model = nn.DataParallel(model)
        
        return model
    
    def _init_datasets(self):
        """初始化数据集"""
        args = self.args
        
        train_dataset = None
        eval_dataset = None
        test_dataset = None
        
        if args.train_file:
            train_dataset = ContractNLIDataset(
                data_path=args.train_file,
                tokenizer=self.tokenizer,
                max_length=args.max_length,
                hypotheses=NDA_HYPOTHESES
            )
            logger.info(f"Train dataset size: {len(train_dataset)}")
        
        if args.eval_file:
            eval_dataset = ContractNLIDataset(
                data_path=args.eval_file,
                tokenizer=self.tokenizer,
                max_length=args.max_length,
                hypotheses=NDA_HYPOTHESES
            )
            logger.info(f"Eval dataset size: {len(eval_dataset)}")
        
        if args.test_file:
            test_dataset = ContractNLIDataset(
                data_path=args.test_file,
                tokenizer=self.tokenizer,
                max_length=args.max_length,
                hypotheses=NDA_HYPOTHESES
            )
            logger.info(f"Test dataset size: {len(test_dataset)}")
        
        return train_dataset, eval_dataset, test_dataset
    
    def _init_optimizer(self):
        """初始化优化器和学习率调度器"""
        args = self.args
        
        # 参数分组
        no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias']
        
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay) and 'bert' in n],
                'weight_decay': args.weight_decay,
                'lr': args.learning_rate
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay) and 'bert' in n],
                'weight_decay': 0.0,
                'lr': args.learning_rate
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay) and 'bert' not in n],
                'weight_decay': args.weight_decay,
                'lr': args.learning_rate * args.classifier_lr_multiplier
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay) and 'bert' not in n],
                'weight_decay': 0.0,
                'lr': args.learning_rate * args.classifier_lr_multiplier
            }
        ]
        
        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=args.learning_rate,
            eps=args.adam_epsilon,
            betas=(args.adam_beta1, args.adam_beta2)
        )
        
        # 计算总训练步数
        if self.train_dataset:
            num_training_steps = (
                len(self.train_dataset) // args.batch_size // args.gradient_accumulation_steps
            ) * args.num_epochs
            num_warmup_steps = int(num_training_steps * args.warmup_ratio)
        else:
            num_training_steps = 1000
            num_warmup_steps = 100
        
        # 选择学习率调度器
        if args.scheduler_type == 'linear':
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        elif args.scheduler_type == 'cosine':
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        elif args.scheduler_type == 'cosine_restart':
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=num_training_steps // args.num_epochs,
                T_mult=2
            )
        elif args.scheduler_type == 'onecycle':
            scheduler = OneCycleLR(
                optimizer,
                max_lr=args.learning_rate,
                total_steps=num_training_steps,
                pct_start=args.warmup_ratio
            )
        else:
            scheduler = None
        
        return optimizer, scheduler
    
    def _init_criterion(self):
        """初始化损失函数"""
        args = self.args
        
        if args.loss_type == 'ce':
            criterion = nn.CrossEntropyLoss(
                label_smoothing=args.label_smoothing if args.label_smoothing > 0 else 0.0
            )
        elif args.loss_type == 'focal':
            criterion = FocalLoss(gamma=args.focal_gamma)
        elif args.loss_type == 'label_smoothing':
            criterion = LabelSmoothingLoss(
                num_classes=args.num_labels,
                smoothing=args.label_smoothing
            )
        else:
            criterion = nn.CrossEntropyLoss()
        
        return criterion
    
    def _init_tracking(self):
        """初始化实验跟踪"""
        args = self.args
        writer = None
        
        if args.use_tensorboard and TENSORBOARD_AVAILABLE:
            writer = SummaryWriter(log_dir=str(self.output_dir / 'tensorboard'))
            logger.info("Initialized TensorBoard tracking")
        
        return writer
    
    def train(self):
        """训练模型"""
        args = self.args
        
        if self.train_dataset is None:
            raise ValueError("No training dataset provided")
        
        # 创建数据加载器
        train_dataloader = create_dataloader(
            self.train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers
        )
        
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(self.train_dataset)}")
        logger.info(f"  Num Epochs = {args.num_epochs}")
        logger.info(f"  Batch size = {args.batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        
        # 训练循环
        for epoch in range(args.num_epochs):
            self.model.train()
            epoch_loss = 0.0
            epoch_steps = 0
            
            progress_bar = tqdm(
                train_dataloader,
                desc=f"Epoch {epoch + 1}/{args.num_epochs}",
                disable=not args.show_progress
            )
            
            for step, batch in enumerate(progress_bar):
                # 移动数据到设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # 前向传播
                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    token_type_ids=batch.get('token_type_ids'),
                    labels=batch.get('labels')
                )
                
                # 计算损失
                if hasattr(outputs, 'loss') and outputs.loss is not None:
                    loss = outputs.loss
                elif isinstance(outputs, dict) and 'loss' in outputs:
                    loss = outputs['loss']
                else:
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs['logits']
                    loss = self.criterion(logits, batch['labels'])
                
                # 梯度累积
                if args.gradient_accumulation_steps > 1:
                    loss = loss / args.gradient_accumulation_steps
                
                # 反向传播
                loss.backward()
                
                epoch_loss += loss.item()
                epoch_steps += 1
                
                # 更新参数
                if (step + 1) % args.gradient_accumulation_steps == 0:
                    # 梯度裁剪
                    if args.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), 
                            args.max_grad_norm
                        )
                    
                    self.optimizer.step()
                    if self.scheduler:
                        self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                    
                    # 更新进度条
                    progress_bar.set_postfix({
                        'loss': f'{loss.item() * args.gradient_accumulation_steps:.4f}',
                        'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
                    })
                    
                    # 记录日志
                    if self.global_step % args.logging_steps == 0:
                        self._log_metrics({
                            'train/loss': loss.item() * args.gradient_accumulation_steps,
                            'train/learning_rate': self.optimizer.param_groups[0]['lr'],
                            'train/epoch': epoch + (step + 1) / len(train_dataloader)
                        })
                    
                    # 评估
                    if args.eval_steps > 0 and self.global_step % args.eval_steps == 0:
                        if self.eval_dataset:
                            eval_metrics = self.evaluate()
                            self._log_metrics({f'eval/{k}': v for k, v in eval_metrics.items()})
                            
                            # 早停检查
                            if self._check_early_stopping(eval_metrics):
                                logger.info("Early stopping triggered")
                                return
                            
                            self.model.train()
                    
                    # 保存检查点
                    if args.save_steps > 0 and self.global_step % args.save_steps == 0:
                        self._save_checkpoint(f'checkpoint-{self.global_step}')
            
            # Epoch结束
            avg_epoch_loss = epoch_loss / epoch_steps
            logger.info(f"Epoch {epoch + 1} - Average Loss: {avg_epoch_loss:.4f}")
            
            # Epoch级别评估
            if self.eval_dataset:
                eval_metrics = self.evaluate()
                logger.info(f"Epoch {epoch + 1} - Eval Metrics: {eval_metrics}")
                self._log_metrics({f'eval/{k}': v for k, v in eval_metrics.items()})
                
                # 保存最佳模型
                if eval_metrics.get('f1', eval_metrics.get('accuracy', 0)) > self.best_metric:
                    self.best_metric = eval_metrics.get('f1', eval_metrics.get('accuracy', 0))
                    self._save_checkpoint('best_model')
                    logger.info(f"New best model saved with metric: {self.best_metric:.4f}")
                
                # 早停检查
                if self._check_early_stopping(eval_metrics):
                    logger.info("Early stopping triggered")
                    break
            
            # 保存Epoch检查点
            if args.save_each_epoch:
                self._save_checkpoint(f'epoch-{epoch + 1}')
        
        # 训练结束
        logger.info("Training completed!")
        self._save_checkpoint('final_model')
        
        # 最终测试
        if self.test_dataset:
            test_metrics = self.evaluate(test=True)
            logger.info(f"Test Metrics: {test_metrics}")
            self._log_metrics({f'test/{k}': v for k, v in test_metrics.items()})
        
        # 关闭跟踪
        if self.writer:
            self.writer.close()
    
    def evaluate(self, test: bool = False) -> Dict[str, float]:
        """评估模型"""
        dataset = self.test_dataset if test else self.eval_dataset
        
        if dataset is None:
            return {}
        
        dataloader = create_dataloader(
            dataset,
            batch_size=self.args.eval_batch_size,
            shuffle=False,
            num_workers=self.args.num_workers
        )
        
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        all_probs = []
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating", disable=not self.args.show_progress):
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    token_type_ids=batch.get('token_type_ids'),
                    labels=batch.get('labels')
                )
                
                # 获取logits
                if hasattr(outputs, 'logits'):
                    logits = outputs.logits
                elif isinstance(outputs, dict):
                    logits = outputs.get('logits')
                    if logits is None:
                        logits = outputs.get('nli_logits')
                else:
                    logits = outputs
                
                # 计算损失
                if batch.get('labels') is not None:
                    if hasattr(outputs, 'loss') and outputs.loss is not None:
                        total_loss += outputs.loss.item()
                    elif isinstance(outputs, dict) and 'loss' in outputs:
                        total_loss += outputs['loss'].item()
                    else:
                        total_loss += self.criterion(logits, batch['labels']).item()
                    num_batches += 1
                
                # 获取预测
                probs = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy().tolist())
                all_probs.extend(probs.cpu().numpy().tolist())
                
                if batch.get('labels') is not None:
                    all_labels.extend(batch['labels'].cpu().numpy().tolist())
        
        # 计算指标
        metrics = {}
        
        if all_labels:
            metrics['loss'] = total_loss / num_batches if num_batches > 0 else 0.0
            metrics['accuracy'] = MetricsCalculator.accuracy(all_predictions, all_labels)
            
            prf = MetricsCalculator.precision_recall_f1(all_predictions, all_labels)
            metrics['precision'] = prf['precision']
            metrics['recall'] = prf['recall']
            metrics['f1'] = prf['f1']
            
            # 每个类别的指标
            for cls, cls_metrics in prf['per_class'].items():
                cls_name = LABEL_MAP_REVERSE.get(cls, str(cls))
                metrics[f'f1_{cls_name}'] = cls_metrics['f1']
        
        return metrics

    def predict(self, texts: List[str], hypotheses: List[str] = None) -> List[Dict]:
        """对文本进行预测"""
        self.model.eval()
        
        results = []
        
        with torch.no_grad():
            for i, text in enumerate(texts):
                hypothesis = hypotheses[i] if hypotheses else ""
                
                # Tokenize
                encoding = self.tokenizer(
                    hypothesis,
                    text,
                    max_length=self.args.max_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                
                # 移动到设备
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                token_type_ids = encoding.get('token_type_ids')
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(self.device)
                
                # 预测
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
                
                # 获取logits
                if hasattr(outputs, 'logits'):
                    logits = outputs.logits
                elif isinstance(outputs, dict):
                    logits = (outputs.get('logits') if outputs.get('logits') is not None else outputs.get('nli_logits'))
                else:
                    logits = outputs
                
                probs = torch.softmax(logits, dim=-1)
                prediction = torch.argmax(logits, dim=-1).item()
                
                results.append({
                    'text': text[:200] + '...' if len(text) > 200 else text,
                    'hypothesis': hypothesis,
                    'prediction': LABEL_MAP_REVERSE.get(prediction, str(prediction)),
                    'confidence': probs[0][prediction].item(),
                    'probabilities': {
                        LABEL_MAP_REVERSE.get(i, str(i)): p.item() 
                        for i, p in enumerate(probs[0])
                    }
                })
        
        return results
    
    def _log_metrics(self, metrics: Dict[str, float]):
        """记录指标"""
        # TensorBoard
        if self.writer:
            for key, value in metrics.items():
                self.writer.add_scalar(key, value, self.global_step)
        
        # 控制台日志
        if self.args.debug:
            logger.debug(f"Step {self.global_step}: {metrics}")
    
    def _save_checkpoint(self, name: str):
        """保存检查点"""
        checkpoint_dir = self.output_dir / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存模型
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        torch.save(model_to_save.state_dict(), checkpoint_dir / 'pytorch_model.bin')
        
        # 保存tokenizer
        self.tokenizer.save_pretrained(checkpoint_dir)
        
        # 保存训练状态
        training_state = {
            'global_step': self.global_step,
            'best_metric': self.best_metric,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'args': vars(self.args)
        }
        torch.save(training_state, checkpoint_dir / 'training_state.bin')
        # 保存配置
        with open(checkpoint_dir / 'config.json', 'w') as f:
            json.dump(vars(self.args), f, indent=2, default=str)
        
        logger.info(f"Checkpoint saved to {checkpoint_dir}")
    
    def _load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint_dir = Path(checkpoint_path)
        
        # 加载模型权重
        model_path = checkpoint_dir / 'pytorch_model.bin'
        if model_path.exists():
            state_dict = torch.load(model_path, map_location=self.device)
            model_to_load = self.model.module if hasattr(self.model, 'module') else self.model
            model_to_load.load_state_dict(state_dict)
            logger.info(f"Model loaded from {model_path}")
        
        # 加载训练状态
        state_path = checkpoint_dir / 'training_state.bin'
        if state_path.exists():
            training_state = torch.load(state_path, map_location=self.device)
            self.global_step = training_state.get('global_step', 0)
            self.best_metric = training_state.get('best_metric', 0.0)
            
            if training_state.get('optimizer_state_dict'):
                self.optimizer.load_state_dict(training_state['optimizer_state_dict'])
            
            if self.scheduler and training_state.get('scheduler_state_dict'):
                self.scheduler.load_state_dict(training_state['scheduler_state_dict'])
            
            logger.info(f"Training state loaded from {state_path}")
    
    def _check_early_stopping(self, metrics: Dict[str, float]) -> bool:
        """检查是否应该早停"""
        if self.args.early_stopping_patience <= 0:
            return False
        
        current_metric = metrics.get('f1', metrics.get('accuracy', 0))
        
        if current_metric > self.best_metric:
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        
        if self.patience_counter >= self.args.early_stopping_patience:
            return True
        
        return False


class MultiTaskTrainer(Trainer):
    """多任务训练器"""
    
    def __init__(self, args):
        super().__init__(args)
        
        # 任务权重
        self.task_weights = {
            'nli': args.nli_weight,
            'clause': args.clause_weight,
            'risk': args.risk_weight
        }
    
    def _compute_multitask_loss(self, outputs: Dict, batch: Dict) -> torch.Tensor:
        """计算多任务损失"""
        total_loss = 0.0
        
        # NLI损失
        if 'nli_logits' in outputs and 'nli_labels' in batch:
            nli_loss = self.criterion(outputs['nli_logits'], batch['nli_labels'])
            total_loss += self.task_weights['nli'] * nli_loss
        
        # 条款分类损失
        if 'clause_logits' in outputs and 'clause_labels' in batch:
            clause_loss = self.criterion(outputs['clause_logits'], batch['clause_labels'])
            total_loss += self.task_weights['clause'] * clause_loss
        
        # 风险检测损失
        if 'risk_logits' in outputs and 'risk_labels' in batch:
            risk_loss = nn.BCEWithLogitsLoss()(outputs['risk_logits'], batch['risk_labels'].float())
            total_loss += self.task_weights['risk'] * risk_loss
        
        return total_loss

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Contract Review Model Training')
    
    # 数据参数
    parser.add_argument('--train_file', type=str, default=None, help='Training data file')
    parser.add_argument('--eval_file', type=str, default=None, help='Evaluation data file')
    parser.add_argument('--test_file', type=str, default=None, help='Test data file')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    
    # 模型参数
    parser.add_argument('--model_name', type=str, default='bert-base-uncased',
                        help='Pretrained model name or path')
    parser.add_argument('--model_type', type=str, default='nli',
                        choices=['nli', 'review', 'multitask', 'clause', 'risk'],
                        help='Model type')
    parser.add_argument('--num_labels', type=int, default=3, help='Number of NLI labels')
    parser.add_argument('--num_clause_types', type=int, default=15, help='Number of clause types')
    parser.add_argument('--num_risk_types', type=int, default=10, help='Number of risk types')
    parser.add_argument('--max_length', type=int, default=512, help='Maximum sequence length')
    parser.add_argument('--pretrained_path', type=str, default=None,
                        help='Path to pretrained model weights')
    parser.add_argument('--freeze_layers', type=int, default=0,
                        help='Number of BERT layers to freeze')
    
    # 训练参数
    parser.add_argument('--num_epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Training batch size')
    parser.add_argument('--eval_batch_size', type=int, default=32, help='Evaluation batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--classifier_lr_multiplier', type=float, default=10.0,
                        help='Learning rate multiplier for classifier layers')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--adam_epsilon', type=float, default=1e-8, help='Adam epsilon')
    parser.add_argument('--adam_beta1', type=float, default=0.9, help='Adam beta1')
    parser.add_argument('--adam_beta2', type=float, default=0.999, help='Adam beta2')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Max gradient norm')
    parser.add_argument('--warmup_ratio', type=float, default=0.1, help='Warmup ratio')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help='Gradient accumulation steps')
    # 学习率调度器
    parser.add_argument('--scheduler_type', type=str, default='linear',
                        choices=['linear', 'cosine', 'cosine_restart', 'onecycle', 'none'],
                        help='Learning rate scheduler type')
    # 损失函数
    parser.add_argument('--loss_type', type=str, default='ce',
                        choices=['ce', 'focal', 'label_smoothing'],
                        help='Loss function type')
    parser.add_argument('--label_smoothing', type=float, default=0.0,
                        help='Label smoothing factor')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma')
    # 多任务学习参数
    parser.add_argument('--nli_weight', type=float, default=1.0, help='NLI task weight')
    parser.add_argument('--clause_weight', type=float, default=1.0, help='Clause task weight')
    parser.add_argument('--risk_weight', type=float, default=1.0, help='Risk task weight')
    # 早停参数
    parser.add_argument('--early_stopping_patience', type=int, default=3,
                        help='Early stopping patience (0 to disable)')
    # 日志和保存参数
    parser.add_argument('--logging_steps', type=int, default=100, help='Logging interval')
    parser.add_argument('--eval_steps', type=int, default=500, help='Evaluation interval')
    parser.add_argument('--save_steps', type=int, default=1000, help='Checkpoint save interval')
    parser.add_argument('--save_each_epoch', action='store_true', help='Save checkpoint each epoch')
    # 实验跟踪
    parser.add_argument('--use_tensorboard', action='store_true', help='Use TensorBoard')
    # 其他参数
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (auto, cpu, cuda, mps)')
    parser.add_argument('--n_gpu', type=int, default=1, help='Number of GPUs')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--show_progress', action='store_true', help='Show progress bar')
    parser.add_argument('--debug', action='store_true', help='Debug mode')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Resume training from checkpoint')
    args = parser.parse_args()
    return args

def main():
    """主函数"""
    args = parse_args()
    
    # 打印配置
    logger.info("Training Configuration:")
    for key, value in vars(args).items():
        logger.info(f"  {key}: {value}")
    
    # 选择训练器
    if args.model_type == 'multitask':
        trainer = MultiTaskTrainer(args)
    else:
        trainer = Trainer(args)
    
    # 从检查点恢复
    if args.resume_from:
        trainer._load_checkpoint(args.resume_from)
    
    # 开始训练
    trainer.train()
def train_with_cross_validation(args, n_folds: int = 5):
    """K折交叉验证训练"""
    from sklearn.model_selection import KFold
    
    # 加载完整数据集
    full_dataset = ContractNLIDataset(
        data_path=args.train_file,
        tokenizer=AutoTokenizer.from_pretrained(args.model_name),
        max_length=args.max_length
    )
    
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=args.seed)
    
    fold_metrics = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(full_dataset)):
        logger.info(f"\n{'='*50}")
        logger.info(f"Fold {fold + 1}/{n_folds}")
        logger.info(f"{'='*50}\n")
        
        # 创建fold数据集
        train_subset = torch.utils.data.Subset(full_dataset, train_idx)
        val_subset = torch.utils.data.Subset(full_dataset, val_idx)
        
        # 修改输出目录
        fold_args = argparse.Namespace(**vars(args))
        fold_args.output_dir = f"{args.output_dir}/fold_{fold + 1}"
        
        # 创建训练器
        trainer = Trainer(fold_args)
        trainer.train_dataset = train_subset
        trainer.eval_dataset = val_subset
        
        # 训练
        trainer.train()
        
        # 评估
        metrics = trainer.evaluate()
        fold_metrics.append(metrics)
        
        logger.info(f"Fold {fold + 1} metrics: {metrics}")
    
    # 汇总结果
    logger.info("\n" + "="*50)
    logger.info("Cross-Validation Results")
    logger.info("="*50)
    
    avg_metrics = {}
    for key in fold_metrics[0].keys():
        values = [m[key] for m in fold_metrics]
        avg_metrics[key] = {
            'mean': np.mean(values),
            'std': np.std(values)
        }
        logger.info(f"{key}: {avg_metrics[key]['mean']:.4f} ± {avg_metrics[key]['std']:.4f}")
    
    return avg_metrics

if __name__ == '__main__':
    main()