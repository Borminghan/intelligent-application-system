import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel, AutoModel, AutoConfig
from typing import Optional, Tuple, Dict, List
import torch.nn.functional as F
class ContractNLIModel(BertPreTrainedModel):
    """
    基于BERT的合同NLI模型
    用于判断合同条款与假设之间的蕴含关系
    """
    def __init__(self, config, num_labels=3):
        super().__init__(config)
        self.num_labels = num_labels
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        # 分类头
        self.classifier = nn.Linear(config.hidden_size, num_labels)
        
        # Span预测头
        self.span_start = nn.Linear(config.hidden_size, 1)
        self.span_end = nn.Linear(config.hidden_size, 1)
        
        self.init_weights()
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        span_labels: Optional[torch.Tensor] = None,
        **kwargs
    ):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        
        sequence_output = outputs.last_hidden_state
        pooled_output = outputs.pooler_output
        
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        # Span预测
        span_start_logits = self.span_start(sequence_output).squeeze(-1)
        span_end_logits = self.span_end(sequence_output).squeeze(-1)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            
            if span_labels is not None:
                # 添加span损失
                span_loss_fct = nn.BCEWithLogitsLoss()
                span_loss = span_loss_fct(span_start_logits, span_labels.float())
                loss = loss + 0.5 * span_loss
        
        return {
            'loss': loss,
            'logits': logits,
            'span_start_logits': span_start_logits,
            'span_end_logits': span_end_logits,
            'hidden_states': sequence_output
        }


class ClauseClassifier(nn.Module):
    """
    条款分类器
    用于识别合同中的各类条款类型
    """
    CLAUSE_TYPES = [
        'payment',           # 付款条款
        'termination',       # 终止条款
        'confidentiality',   # 保密条款
        'liability',         # 责任条款
        'indemnification',   # 赔偿条款
        'warranty',          # 保证条款
        'force_majeure',     # 不可抗力
        'dispute_resolution',# 争议解决
        'intellectual_property', # 知识产权
        'non_compete',       # 竞业禁止
        'assignment',        # 转让条款
        'amendment',         # 修改条款
        'governing_law',     # 适用法律
        'notice',            # 通知条款
        'other'              # 其他
    ]
    
    def __init__(self, model_name='bert-base-uncased', num_classes=15):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        self.num_classes = num_classes
        
        self.classifier = nn.Sequential(
            nn.Linear(self.config.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        pooled_output = outputs.pooler_output
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits,
            'probabilities': F.softmax(logits, dim=-1)
        }


class RiskDetector(nn.Module):
    """
    风险检测模型
    识别合同中的潜在法律风险
    """
    RISK_TYPES = [
        'ambiguous_terms',      # 模糊条款
        'missing_clause',       # 缺失条款
        'unfair_terms',         # 不公平条款
        'compliance_issue',     # 合规问题
        'liability_risk',       # 责任风险
        'termination_risk',     # 终止风险
        'payment_risk',         # 支付风险
        'ip_risk',              # 知识产权风险
        'confidentiality_risk', # 保密风险
        'jurisdiction_risk'     # 管辖权风险
    ]
    
    def __init__(self, model_name='bert-base-uncased', num_risk_types=10):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        self.num_risk_types = num_risk_types
        
        # 多标签分类
        self.risk_classifier = nn.Sequential(
            nn.Linear(self.config.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_risk_types)
        )
        
        # 风险等级预测
        self.risk_level_predictor = nn.Sequential(
            nn.Linear(self.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 5)
        )
        
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, 
                risk_labels=None, level_labels=None):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        pooled_output = outputs.pooler_output
        
        risk_logits = self.risk_classifier(pooled_output)
        level_logits = self.risk_level_predictor(pooled_output)
        
        loss = None
        if risk_labels is not None:
            # 多标签分类使用BCEWithLogitsLoss
            risk_loss_fct = nn.BCEWithLogitsLoss()
            loss = risk_loss_fct(risk_logits, risk_labels.float())
            
            if level_labels is not None:
                level_loss_fct = nn.CrossEntropyLoss()
                level_loss = level_loss_fct(level_logits, level_labels)
                loss = loss + 0.5 * level_loss
        
        return {
            'loss': loss,
            'risk_logits': risk_logits,
            'level_logits': level_logits,
            'risk_probs': torch.sigmoid(risk_logits),
            'level_probs': F.softmax(level_logits, dim=-1)
        }


class ClauseComparisonModel(nn.Module):
    """
    条款比对模型
    用于比较标准条款与实际条款的相似度和差异
    """
    def __init__(self, model_name='bert-base-uncased'):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        # 相似度计算层
        self.similarity_layer = nn.Sequential(
            nn.Linear(self.config.hidden_size * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        # 差异类型分类
        self.diff_classifier = nn.Sequential(
            nn.Linear(self.config.hidden_size * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 5)
        )
        
    def forward(self, input_ids_a, input_ids_b, attention_mask_a=None, 
                attention_mask_b=None, similarity_labels=None, diff_labels=None):
        # 编码两个条款
        outputs_a = self.bert(input_ids_a, attention_mask=attention_mask_a)
        outputs_b = self.bert(input_ids_b, attention_mask=attention_mask_b)
        
        pooled_a = outputs_a.pooler_output
        pooled_b = outputs_b.pooler_output
        
        # 计算差异特征
        diff = torch.abs(pooled_a - pooled_b)
        combined = torch.cat([pooled_a, pooled_b, diff], dim=-1)
        
        similarity = self.similarity_layer(combined)
        diff_logits = self.diff_classifier(combined)
        
        loss = None
        if similarity_labels is not None:
            sim_loss = nn.MSELoss()(similarity.squeeze(), similarity_labels.float())
            loss = sim_loss
            
            if diff_labels is not None:
                diff_loss = nn.CrossEntropyLoss()(diff_logits, diff_labels)
                loss = loss + diff_loss
        
        return {
            'loss': loss,
            'similarity': similarity,
            'diff_logits': diff_logits,
            'embedding_a': pooled_a,
            'embedding_b': pooled_b
        }

class ContractReviewModel(nn.Module):
    """
    综合合同审查模型
    整合所有子模型进行端到端的合同审查
    """
    def __init__(self, model_name='bert-base-uncased', num_nli_labels=3, 
                 num_clause_types=15, num_risk_types=10):
        super().__init__()
        
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        # 共享BERT编码器后的各个任务头
        hidden_size = self.config.hidden_size
        
        # NLI任务头
        self.nli_head = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_nli_labels)
        )
        
        # 条款分类头
        self.clause_head = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_clause_types)
        )
        
        # 风险检测头
        self.risk_head = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_risk_types)
        )
        
        # Span提取头
        self.span_head = nn.Linear(hidden_size, 2)  # start, end
        
    def forward(self, input_ids, attention_mask=None, token_type_ids=None,
                task='nli', labels=None, span_labels=None):
        """
        task: 'nli', 'clause', 'risk', 'span'
        """
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        sequence_output = outputs.last_hidden_state
        pooled_output = outputs.pooler_output
        
        result = {'hidden_states': sequence_output, 'pooled_output': pooled_output}
        
        if task == 'nli':
            logits = self.nli_head(pooled_output)
            result['logits'] = logits
            if labels is not None:
                loss = nn.CrossEntropyLoss()(logits, labels)
                result['loss'] = loss
                
        elif task == 'clause':
            logits = self.clause_head(pooled_output)
            result['logits'] = logits
            if labels is not None:
                loss = nn.CrossEntropyLoss()(logits, labels)
                result['loss'] = loss
                
        elif task == 'risk':
            logits = self.risk_head(pooled_output)
            result['logits'] = logits
            if labels is not None:
                loss = nn.BCEWithLogitsLoss()(logits, labels.float())
                result['loss'] = loss
                
        elif task == 'span':
            span_logits = self.span_head(sequence_output)
            start_logits, end_logits = span_logits.split(1, dim=-1)
            start_logits = start_logits.squeeze(-1)
            end_logits = end_logits.squeeze(-1)
            result['start_logits'] = start_logits
            result['end_logits'] = end_logits
            
            if span_labels is not None:
                start_labels, end_labels = span_labels[:, 0], span_labels[:, 1]
                loss_fct = nn.CrossEntropyLoss()
                start_loss = loss_fct(start_logits, start_labels)
                end_loss = loss_fct(end_logits, end_labels)
                result['loss'] = (start_loss + end_loss) / 2
        
        return result

class VersionDiffModel(nn.Module):
    """
    版本差异检测模型
    用于检测合同不同版本之间的差异
    """
    DIFF_TYPES = [
        'addition',      # 新增
        'deletion',      # 删除
        'modification',  # 修改
        'reorder',       # 重排序
        'no_change'      # 无变化
    ]
    
    def __init__(self, model_name='bert-base-uncased'):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        hidden_size = self.config.hidden_size
        
        # 序列标注头（标记每个token的变化类型）
        self.token_classifier = nn.Linear(hidden_size * 2, len(self.DIFF_TYPES))
        
        # 句子级别差异分类
        self.sentence_classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, len(self.DIFF_TYPES))
        )
        
        # 重要性评分
        self.importance_scorer = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
    def forward(self, input_ids_v1, input_ids_v2, attention_mask_v1=None, 
                attention_mask_v2=None, token_labels=None, sentence_labels=None):
        # 编码两个版本
        outputs_v1 = self.bert(input_ids_v1, attention_mask=attention_mask_v1)
        outputs_v2 = self.bert(input_ids_v2, attention_mask=attention_mask_v2)
        
        seq_v1 = outputs_v1.last_hidden_state
        seq_v2 = outputs_v2.last_hidden_state
        pooled_v1 = outputs_v1.pooler_output
        pooled_v2 = outputs_v2.pooler_output
        
        # 对齐序列长度
        max_len = max(seq_v1.shape[1], seq_v2.shape[1])
        if seq_v1.shape[1] < max_len:
            padding = torch.zeros(seq_v1.shape[0], max_len - seq_v1.shape[1], 
                                  seq_v1.shape[2], device=seq_v1.device)
            seq_v1 = torch.cat([seq_v1, padding], dim=1)
        if seq_v2.shape[1] < max_len:
            padding = torch.zeros(seq_v2.shape[0], max_len - seq_v2.shape[1], 
                                  seq_v2.shape[2], device=seq_v2.device)
            seq_v2 = torch.cat([seq_v2, padding], dim=1)
        
        # 拼接特征
        combined_seq = torch.cat([seq_v1, seq_v2], dim=-1)
        combined_pooled = torch.cat([pooled_v1, pooled_v2], dim=-1)
        
        # Token级别分类
        token_logits = self.token_classifier(combined_seq)
        
        # 句子级别分类
        sentence_logits = self.sentence_classifier(combined_pooled)
        
        # 重要性评分
        importance = self.importance_scorer(combined_pooled)
        
        loss = None
        if token_labels is not None:
            token_loss = nn.CrossEntropyLoss()(
                token_logits.view(-1, len(self.DIFF_TYPES)), 
                token_labels.view(-1)
            )
            loss = token_loss
            
        if sentence_labels is not None:
            sentence_loss = nn.CrossEntropyLoss()(sentence_logits, sentence_labels)
            loss = loss + sentence_loss if loss is not None else sentence_loss
        
        return {
            'loss': loss,
            'token_logits': token_logits,
            'sentence_logits': sentence_logits,
            'importance': importance,
            'embedding_v1': pooled_v1,
            'embedding_v2': pooled_v2
        }

class MultiTaskContractModel(nn.Module):
    """
    多任务合同审查模型
    同时处理NLI、条款分类、风险检测等多个任务
    """
    def __init__(self, model_name='bert-base-uncased', 
                 num_nli_labels=3,
                 num_clause_types=15, 
                 num_risk_types=10,
                 freeze_bert_layers=0):
        super().__init__()
        
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        # 冻结部分BERT层
        if freeze_bert_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i, layer in enumerate(self.bert.encoder.layer):
                if i < freeze_bert_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
        
        hidden_size = self.config.hidden_size
        
        # 共享的特征提取层
        self.shared_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # NLI任务头
        self.nli_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_nli_labels)
        )
        
        # 条款分类任务头
        self.clause_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_clause_types)
        )
        
        # 风险检测任务头
        self.risk_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_risk_types)
        )
        
        # Span预测头
        self.span_start_head = nn.Linear(hidden_size, 1)
        self.span_end_head = nn.Linear(hidden_size, 1)
        
        # 任务权重
        self.task_weights = nn.Parameter(torch.ones(4))
        
    def forward(self, input_ids, attention_mask=None, token_type_ids=None,
                nli_labels=None, clause_labels=None, risk_labels=None,
                span_start_labels=None, span_end_labels=None,
                tasks=None):
        """
        tasks: list of tasks to perform, e.g., ['nli', 'clause', 'risk', 'span']
        """
        if tasks is None:
            tasks = ['nli']
            
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        sequence_output = outputs.last_hidden_state
        pooled_output = outputs.pooler_output
        
        # 共享特征
        shared_features = self.shared_layer(pooled_output)
        
        result = {
            'hidden_states': sequence_output,
            'pooled_output': pooled_output
        }
        
        total_loss = 0
        task_weights = F.softmax(self.task_weights, dim=0)
        
        if 'nli' in tasks:
            nli_logits = self.nli_head(shared_features)
            result['nli_logits'] = nli_logits
            result['nli_probs'] = F.softmax(nli_logits, dim=-1)
            
            if nli_labels is not None:
                nli_loss = nn.CrossEntropyLoss()(nli_logits, nli_labels)
                total_loss += task_weights[0] * nli_loss
                result['nli_loss'] = nli_loss
                
        if 'clause' in tasks:
            clause_logits = self.clause_head(shared_features)
            result['clause_logits'] = clause_logits
            result['clause_probs'] = F.softmax(clause_logits, dim=-1)
            
            if clause_labels is not None:
                clause_loss = nn.CrossEntropyLoss()(clause_logits, clause_labels)
                total_loss += task_weights[1] * clause_loss
                result['clause_loss'] = clause_loss
                
        if 'risk' in tasks:
            risk_logits = self.risk_head(shared_features)
            result['risk_logits'] = risk_logits
            result['risk_probs'] = torch.sigmoid(risk_logits)
            
            if risk_labels is not None:
                risk_loss = nn.BCEWithLogitsLoss()(risk_logits, risk_labels.float())
                total_loss += task_weights[2] * risk_loss
                result['risk_loss'] = risk_loss
                
        if 'span' in tasks:
            span_start_logits = self.span_start_head(sequence_output).squeeze(-1)
            span_end_logits = self.span_end_head(sequence_output).squeeze(-1)
            result['span_start_logits'] = span_start_logits
            result['span_end_logits'] = span_end_logits
            
            if span_start_labels is not None and span_end_labels is not None:
                start_loss = nn.CrossEntropyLoss()(span_start_logits, span_start_labels)
                end_loss = nn.CrossEntropyLoss()(span_end_logits, span_end_labels)
                span_loss = (start_loss + end_loss) / 2
                total_loss += task_weights[3] * span_loss
                result['span_loss'] = span_loss
        
        if total_loss > 0:
            result['loss'] = total_loss
            
        return result

def get_model(model_type='nli', model_name='bert-base-uncased', **kwargs):
    """
    根据类型获取模型
    """
    if model_type == 'nli':
        from transformers import BertConfig
        config = BertConfig.from_pretrained(model_name)
        model = ContractNLIModel(config, num_labels=kwargs.get('num_labels', 3))
    elif model_type == 'clause':
        model = ClauseClassifier(
            model_name=model_name,
            num_classes=kwargs.get('num_classes', 15)
        )
    elif model_type == 'risk':
        model = RiskDetector(
            model_name=model_name,
            num_risk_types=kwargs.get('num_risk_types', 10)
        )
    elif model_type == 'comparison':
        model = ClauseComparisonModel(model_name=model_name)
    elif model_type == 'version_diff':
        model = VersionDiffModel(model_name=model_name)
    elif model_type == 'multi_task':
        model = MultiTaskContractModel(
            model_name=model_name,
            num_nli_labels=kwargs.get('num_nli_labels', 3),
            num_clause_types=kwargs.get('num_clause_types', 15),
            num_risk_types=kwargs.get('num_risk_types', 10),
            freeze_bert_layers=kwargs.get('freeze_bert_layers', 0)
        )
    elif model_type == 'review':
        model = ContractReviewModel(
            model_name=model_name,
            num_nli_labels=kwargs.get('num_nli_labels', 3),
            num_clause_types=kwargs.get('num_clause_types', 15),
            num_risk_types=kwargs.get('num_risk_types', 10)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model

def load_model(model_path, model_type='nli', model_name='bert-base-uncased', 
               device='cpu', **kwargs):
    """
    加载训练好的模型
    """
    model = get_model(model_type, model_name, **kwargs)
    
    state_dict = torch.load(model_path, map_location=device)
    
    # 处理可能的DataParallel包装
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    return model
class FocalLoss(nn.Module):
    """
    Focal Loss用于处理类别不平衡
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            if isinstance(self.alpha, (list, torch.Tensor)):
                alpha = torch.tensor(self.alpha, device=inputs.device)
                alpha = alpha[targets]
            else:
                alpha = self.alpha
            focal_loss = alpha * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
class LabelSmoothingLoss(nn.Module):
    """
    标签平滑损失
    """
    def __init__(self, num_classes, smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)
        
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))

