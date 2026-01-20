import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from tqdm import tqdm

# 导入自定义模块
from model import get_model
from utils import (
    DocumentParser, TextProcessor, RiskAnalyzer, ReportGenerator,
    ContractDocument, ContractClause, RiskItem, ReviewReport,
    VersionComparator, CacheManager,
    LABEL_MAP, LABEL_MAP_REVERSE, NDA_HYPOTHESES, CLAUSE_TYPES, RISK_TYPES,
    get_device, set_seed, setup_logging
)
logger = logging.getLogger(__name__)
class ContractReviewer:
    """合同审查器"""
    
    def __init__(self, model_path: str, model_type: str = 'nli',
                 device: str = 'auto', use_cache: bool = True):
        """
        初始化合同审查器
        
        Args:
            model_path: 模型路径
            model_type: 模型类型 (nli, review, multitask)
            device: 设备 (auto, cpu, cuda, mps)
            use_cache: 是否使用缓存
        """
        self.model_path = Path(model_path)
        self.model_type = model_type
        self.device = get_device() if device == 'auto' else torch.device(device)
        
        # 加载tokenizer
        self.tokenizer = self._load_tokenizer()
        
        # 加载模型
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()
        
        # 初始化组件
        self.text_processor = TextProcessor()
        self.risk_analyzer = RiskAnalyzer()
        self.report_generator = ReportGenerator()
        self.version_comparator = VersionComparator()
        
        # 缓存
        if use_cache:
            self.cache = CacheManager(cache_dir=str(self.model_path / '.cache'))
        else:
            self.cache = None
        
        logger.info(f"ContractReviewer initialized with model from {model_path}")
        logger.info(f"Using device: {self.device}")
    
    def _load_tokenizer(self):
        """加载tokenizer"""
        tokenizer_path = self.model_path
        
        if (tokenizer_path / 'tokenizer_config.json').exists():
            return AutoTokenizer.from_pretrained(tokenizer_path)
        elif (tokenizer_path / 'config.json').exists():
            with open(tokenizer_path / 'config.json', 'r') as f:
                config = json.load(f)
            model_name = config.get('model_name', 'bert-base-uncased')
            return AutoTokenizer.from_pretrained(model_name)
        else:
            logger.warning("Tokenizer not found, using default bert-base-uncased")
            return AutoTokenizer.from_pretrained('bert-base-uncased')
    
    def _load_model(self):
        """加载模型"""
        # 读取配置
        config_path = self.model_path / 'config.json'
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
        else:
            config = {}
        
        # 创建模型
        model = get_model(
            model_type=self.model_type,
            model_name=config.get('model_name', 'bert-base-uncased'),
            num_labels=config.get('num_labels', 3),
            num_nli_labels=config.get('num_labels', 3),
            num_clause_types=config.get('num_clause_types', 15),
            num_risk_types=config.get('num_risk_types', 10)
        )
        
        # 加载权重
        model_file = self.model_path / 'pytorch_model.bin'
        if model_file.exists():
            state_dict = torch.load(model_file, map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
            logger.info(f"Model weights loaded from {model_file}")
        else:
            logger.warning(f"Model weights not found at {model_file}")
        
        return model
    
    def review_document(self, file_path: str, 
                        hypotheses: Dict[str, str] = None,
                        output_format: str = 'json') -> Union[ReviewReport, Dict]:
        """
        审查合同文档
        Args:
            file_path: 文档路径
            hypotheses: 假设字典（用于NLI分析）
            output_format: 输出格式 (json, html, markdown, report)
        
        Returns:
            审查报告
        """
        hypotheses = hypotheses or NDA_HYPOTHESES
        
        # 解析文档
        logger.info(f"Parsing document: {file_path}")
        text = DocumentParser.parse(file_path)
        
        # 创建文档对象
        document = ContractDocument(
            id=Path(file_path).stem,
            file_name=Path(file_path).name,
            text=text,
            document_type=self._detect_document_type(text)
        )
        
        # 提取条款
        logger.info("Extracting clauses...")
        document.clauses = self._extract_and_classify_clauses(text)
        
        # NLI分析
        logger.info("Running NLI analysis...")
        nli_results = self._run_nli_analysis(text, hypotheses)
        
        # 条款分析
        logger.info("Analyzing clauses...")
        clause_analysis = self._analyze_clauses(document.clauses)
        
        # 风险检测
        logger.info("Detecting risks...")
        risks = self._detect_risks(text, document.clauses)
        
        # 生成报告
        logger.info("Generating report...")
        report = self.report_generator.generate_report(
            document=document,
            nli_results=nli_results,
            clause_analysis=clause_analysis,
            risks=risks
        )
        
        # 输出格式处理
        if output_format == 'json':
            return self._report_to_dict(report)
        else:
            return report
    
    def _detect_document_type(self, text: str) -> str:
        """检测文档类型"""
        text_lower = text.lower()
        
        type_keywords = {
            'nda': ['non-disclosure', 'confidentiality agreement', 'nda', 'confidential information'],
            'employment': ['employment agreement', 'employee', 'employer', 'salary', 'compensation'],
            'service': ['service agreement', 'services', 'contractor', 'deliverables'],
            'license': ['license agreement', 'licensor', 'licensee', 'intellectual property'],
            'purchase': ['purchase agreement', 'buyer', 'seller', 'goods', 'purchase price'],
            'lease': ['lease agreement', 'landlord', 'tenant', 'premises', 'rent'],
            'partnership': ['partnership agreement', 'partners', 'profit sharing'],
            'loan': ['loan agreement', 'lender', 'borrower', 'principal', 'interest rate'],
        }
        
        for doc_type, keywords in type_keywords.items():
            if any(kw in text_lower for kw in keywords):
                return doc_type
        
        return 'general'
    
    def _extract_and_classify_clauses(self, text: str) -> List[ContractClause]:
        """提取并分类条款"""
        # 分割成句子/段落
        paragraphs = self.text_processor.split_into_paragraphs(text)
        
        clauses = []
        for i, para in enumerate(paragraphs):
            if len(para.strip()) < 20:  # 跳过太短的段落
                continue
            
            # 识别条款类型
            clause_type = self.text_processor.identify_clause_type(para)
            
            # 如果使用多任务模型，可以用模型预测
            if self.model_type in ['review', 'multitask']:
                predicted_type, confidence = self._predict_clause_type(para)
                if confidence > 0.7:
                    clause_type = predicted_type
            
            clause = ContractClause(
                id=f"clause_{i}",
                text=para,
                clause_type=clause_type,
                start_pos=text.find(para),
                end_pos=text.find(para) + len(para)
            )
            clauses.append(clause)
        
        return clauses
    
    def _predict_clause_type(self, text: str) -> Tuple[str, float]:
        """使用模型预测条款类型"""
        encoding = self.tokenizer(
            text,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            if hasattr(outputs, 'clause_logits'):
                logits = outputs.clause_logits
            elif isinstance(outputs, dict) and 'clause_logits' in outputs:
                logits = outputs['clause_logits']
            else:
                return 'unknown', 0.0
            
            probs = F.softmax(logits, dim=-1)
            confidence, prediction = torch.max(probs, dim=-1)
            
            # 映射回条款类型
            clause_types = list(CLAUSE_TYPES.keys())
            if prediction.item() < len(clause_types):
                return clause_types[prediction.item()], confidence.item()
            
            return 'unknown', confidence.item()
    
    def _run_nli_analysis(self, text: str, hypotheses: Dict[str, str]) -> List[Dict]:
        """运行NLI分析"""
        results = []
        
        # 将文本分成较小的块进行分析
        chunks = self._split_text_for_nli(text)
        
        for hyp_id, hypothesis in hypotheses.items():
            chunk_results = []
            
            for chunk in chunks:
                # 检查缓存
                cache_key = f"nli_{hash(chunk + hypothesis)}"
                if self.cache:
                    cached = self.cache.get(cache_key)
                    if cached:
                        chunk_results.append(cached)
                        continue
                
                # 预测
                prediction, confidence, probs = self._predict_nli(chunk, hypothesis)
                
                result = {
                    'prediction': prediction,
                    'confidence': confidence,
                    'probabilities': probs
                }
                
                chunk_results.append(result)
                
                # 缓存结果
                if self.cache:
                    self.cache.set(cache_key, result)
            
            # 聚合多个chunk的结果
            aggregated = self._aggregate_nli_results(chunk_results)
            
            results.append({
                'hypothesis_id': hyp_id,
                'hypothesis': hypothesis,
                'prediction': aggregated['prediction'],
                'confidence': aggregated['confidence'],
                'probabilities': aggregated['probabilities']
            })
        
        return results
    
    def _split_text_for_nli(self, text: str, max_length: int = 400) -> List[str]:
        """将文本分割成适合NLI的块"""
        sentences = self.text_processor.split_into_sentences(text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            
            if current_length + sentence_length > max_length:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks if chunks else [text[:2000]]
    
    def _predict_nli(self, premise: str, hypothesis: str) -> Tuple[str, float, Dict]:
        """预测NLI关系"""
        encoding = self.tokenizer(
            hypothesis,
            premise,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        token_type_ids = encoding.get('token_type_ids')
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            elif hasattr(outputs, 'nli_logits'):
                logits = outputs.nli_logits
            elif isinstance(outputs, dict):
                logits = (outputs.get('logits') if outputs.get('logits') is not None else outputs.get('nli_logits'))
            else:
                logits = outputs
            
            probs = F.softmax(logits, dim=-1)
            confidence, prediction = torch.max(probs, dim=-1)
            
            prediction_label = LABEL_MAP_REVERSE.get(prediction.item(), 'NotMentioned')
            
            prob_dict = {
                LABEL_MAP_REVERSE.get(i, str(i)): p.item()
                for i, p in enumerate(probs[0])
            }
            
            return prediction_label, confidence.item(), prob_dict
    
    def _aggregate_nli_results(self, chunk_results: List[Dict]) -> Dict:
        """聚合多个chunk的NLI结果"""
        if not chunk_results:
            return {
                'prediction': 'NotMentioned',
                'confidence': 0.0,
                'probabilities': {}
            }
        
        # 收集所有预测
        predictions = [r['prediction'] for r in chunk_results]
        confidences = [r['confidence'] for r in chunk_results]
        
        # 优先级: Entailment > Contradiction > NotMentioned
        if 'Entailment' in predictions:
            # 找到置信度最高的Entailment
            entailment_results = [
                (r['confidence'], r) for r in chunk_results 
                if r['prediction'] == 'Entailment'
            ]
            best = max(entailment_results, key=lambda x: x[0])
            return {
                'prediction': 'Entailment',
                'confidence': best[0],
                'probabilities': best[1]['probabilities']
            }
        elif 'Contradiction' in predictions:
            contradiction_results = [
                (r['confidence'], r) for r in chunk_results 
                if r['prediction'] == 'Contradiction'
            ]
            best = max(contradiction_results, key=lambda x: x[0])
            return {
                'prediction': 'Contradiction',
                'confidence': best[0],
                'probabilities': best[1]['probabilities']
            }
        else:
            # 返回平均置信度
            avg_confidence = sum(confidences) / len(confidences)
            return {
                'prediction': 'NotMentioned',
                'confidence': avg_confidence,
                'probabilities': chunk_results[0].get('probabilities', {})
            }
    
    def _analyze_clauses(self, clauses: List[ContractClause]) -> List[Dict]:
        """分析条款"""
        analysis_results = []
        
        for clause in clauses:
            analysis = {
                'clause_id': clause.id,
                'clause_type': clause.clause_type,
                'clause_type_name': CLAUSE_TYPES.get(clause.clause_type, clause.clause_type),
                'text': clause.text,
                'text_preview': clause.text[:200] + '...' if len(clause.text) > 200 else clause.text,
                'word_count': len(clause.text.split()),
                'confidence': 0.8  # 默认置信度
            }
            
            # 使用模型预测置信度
            if self.model_type in ['review', 'multitask']:
                _, confidence = self._predict_clause_type(clause.text)
                analysis['confidence'] = confidence
            
            # 提取关键信息
            analysis['key_terms'] = self.text_processor.extract_key_terms(clause.text)
            
            # 检查条款完整性
            analysis['completeness'] = self._check_clause_completeness(clause)
            
            analysis_results.append(analysis)
        
        return analysis_results
    
    def _check_clause_completeness(self, clause: ContractClause) -> Dict:
        """检查条款完整性"""
        completeness = {
            'is_complete': True,
            'missing_elements': [],
            'score': 1.0
        }
        
        clause_type = clause.clause_type
        text_lower = clause.text.lower()
        
        # 根据条款类型检查必要元素
        required_elements = {
            'confidentiality': ['confidential', 'disclose', 'information'],
            'termination': ['terminate', 'notice', 'days'],
            'liability': ['liability', 'damages', 'limit'],
            'indemnification': ['indemnify', 'hold harmless', 'defend'],
            'governing_law': ['govern', 'law', 'jurisdiction'],
            'dispute_resolution': ['dispute', 'arbitration', 'court'],
            'payment': ['payment', 'amount', 'due'],
            'warranty': ['warrant', 'represent', 'guarantee'],
            'intellectual_property': ['intellectual property', 'ownership', 'rights'],
            'non_compete': ['compete', 'restriction', 'period']
        }
        
        if clause_type in required_elements:
            elements = required_elements[clause_type]
            found = sum(1 for elem in elements if elem in text_lower)
            completeness['score'] = found / len(elements)
            completeness['missing_elements'] = [
                elem for elem in elements if elem not in text_lower
            ]
            completeness['is_complete'] = completeness['score'] >= 0.6
        
        return completeness
    
    def _detect_risks(self, text: str, clauses: List[ContractClause]) -> List[RiskItem]:
        """检测风险"""
        all_risks = []
        
        # 文本级别风险分析
        text_risks = self.risk_analyzer.analyze_text(text)
        all_risks.extend(text_risks)
        
        # 条款级别风险分析
        for clause in clauses:
            clause_risks = self.risk_analyzer.analyze_text(clause.text)
            for risk in clause_risks:
                risk.clause_text = clause.text[:300]
                risk.location = (clause.start_pos, clause.end_pos)
            all_risks.extend(clause_risks)
        
        # 检查缺失条款
        missing_clauses = self.risk_analyzer.check_missing_clauses(clauses)
        for missing in missing_clauses:
            risk = RiskItem(
                risk_type='missing_clause',
                risk_level=3,
                description=f"合同缺少{CLAUSE_TYPES.get(missing, missing)}条款",
                clause_text="",
                suggestion=f"建议添加{CLAUSE_TYPES.get(missing, missing)}相关条款",
                location=None
            )
            all_risks.append(risk)
        
        # 使用模型检测风险（如果支持）
        if self.model_type in ['review', 'multitask']:
            model_risks = self._predict_risks(text)
            all_risks.extend(model_risks)
        
        # 去重
        all_risks = self._deduplicate_risks(all_risks)
        
        # 按风险等级排序
        all_risks.sort(key=lambda x: x.risk_level, reverse=True)
        
        return all_risks
    
    def _predict_risks(self, text: str) -> List[RiskItem]:
        """使用模型预测风险"""
        risks = []
        
        # 分块处理
        chunks = self._split_text_for_nli(text, max_length=400)
        
        for chunk in chunks:
            encoding = self.tokenizer(
                chunk,
                max_length=512,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                if hasattr(outputs, 'risk_logits'):
                    risk_logits = outputs.risk_logits
                elif isinstance(outputs, dict) and 'risk_logits' in outputs:
                    risk_logits = outputs['risk_logits']
                else:
                    continue
                
                # 多标签分类
                risk_probs = torch.sigmoid(risk_logits)
                
                risk_types = list(RISK_TYPES.keys())
                for i, prob in enumerate(risk_probs[0]):
                    if prob.item() > 0.5 and i < len(risk_types):
                        risk_type = risk_types[i]
                        risk = RiskItem(
                            risk_type=risk_type,
                            risk_level=int(prob.item() * 5),
                            description=f"模型检测到{RISK_TYPES.get(risk_type, risk_type)}风险",
                            clause_text=chunk[:300],
                            suggestion=f"建议审查{RISK_TYPES.get(risk_type, risk_type)}相关内容",
                            location=None
                        )
                        risks.append(risk)
        
        return risks
    
    def _deduplicate_risks(self, risks: List[RiskItem]) -> List[RiskItem]:
        """去除重复风险"""
        seen = set()
        unique_risks = []
        
        for risk in risks:
            # 创建唯一标识
            key = (risk.risk_type, risk.description[:50])
            if key not in seen:
                seen.add(key)
                unique_risks.append(risk)
        
        return unique_risks
    
    def _report_to_dict(self, report: ReviewReport) -> Dict:
        """将报告转换为字典"""
        return {
            'document_id': report.document_id,
            'document_name': report.document_name,
            'review_date': report.review_date,
            'summary': report.summary,
            'overall_score': report.overall_score,
            'clause_analysis': report.clause_analysis,
            'risk_items': [
                {
                    'risk_type': r.risk_type,
                    'risk_type_name': RISK_TYPES.get(r.risk_type, r.risk_type),
                    'risk_level': r.risk_level,
                    'description': r.description,
                    'clause_text': r.clause_text,
                    'suggestion': r.suggestion
                }
                for r in report.risk_items
            ],
            'nli_results': report.nli_results,
            'recommendations': report.recommendations,
            'metadata': report.metadata
        }
    
    def compare_versions(self, file_path1: str, file_path2: str) -> Dict:
        """比较两个版本的合同"""
        # 解析文档
        text1 = DocumentParser.parse(file_path1)
        text2 = DocumentParser.parse(file_path2)
        
        # 提取条款
        clauses1 = self._extract_and_classify_clauses(text1)
        clauses2 = self._extract_and_classify_clauses(text2)
        
        # 比较
        comparison = {
            'file1': Path(file_path1).name,
            'file2': Path(file_path2).name,
            'overall_similarity': self.version_comparator.get_similarity_ratio(text1, text2),
            'added_clauses': [],
            'removed_clauses': [],
            'modified_clauses': [],
            'unchanged_clauses': []
        }
        
        # 按类型分组条款
        clauses1_by_type = {c.clause_type: c for c in clauses1}
        clauses2_by_type = {c.clause_type: c for c in clauses2}
        
        all_types = set(clauses1_by_type.keys()) | set(clauses2_by_type.keys())
        
        for clause_type in all_types:
            c1 = clauses1_by_type.get(clause_type)
            c2 = clauses2_by_type.get(clause_type)
            
            if c1 and not c2:
                comparison['removed_clauses'].append({
                    'type': clause_type,
                    'type_name': CLAUSE_TYPES.get(clause_type, clause_type),
                    'text': c1.text[:200]
                })
            elif c2 and not c1:
                comparison['added_clauses'].append({
                    'type': clause_type,
                    'type_name': CLAUSE_TYPES.get(clause_type, clause_type),
                    'text': c2.text[:200]
                })
            elif c1 and c2:
                similarity = self.version_comparator.get_similarity_ratio(c1.text, c2.text)
                if similarity < 0.95:
                    diff = self.version_comparator.get_diff(c1.text, c2.text)
                    comparison['modified_clauses'].append({
                        'type': clause_type,
                        'type_name': CLAUSE_TYPES.get(clause_type, clause_type),
                        'similarity': similarity,
                        'diff': diff[:500] if len(diff) > 500 else diff
                    })
                else:
                    comparison['unchanged_clauses'].append({
                        'type': clause_type,
                        'type_name': CLAUSE_TYPES.get(clause_type, clause_type)
                    })
        
        return comparison
    
    def batch_review(self, file_paths: List[str], 
                     output_dir: str = None,
                     hypotheses: Dict[str, str] = None) -> List[Dict]:
        """批量审查合同"""
        results = []
        
        output_dir = Path(output_dir) if output_dir else Path('.')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for file_path in tqdm(file_paths, desc="Reviewing contracts"):
            try:
                result = self.review_document(
                    file_path=file_path,
                    hypotheses=hypotheses,
                    output_format='json'
                )
                
                # 保存单个报告
                output_file = output_dir / f"{Path(file_path).stem}_report.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                
                result['status'] = 'success'
                result['output_file'] = str(output_file)
                
            except Exception as e:
                logger.error(f"Error reviewing {file_path}: {e}")
                result = {
                    'document_name': Path(file_path).name,
                    'status': 'error',
                    'error': str(e)
                }
            
            results.append(result)
        
        # 生成汇总报告
        summary = self._generate_batch_summary(results)
        summary_file = output_dir / 'batch_summary.json'
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        return results
    
    def _generate_batch_summary(self, results: List[Dict]) -> Dict:
        """生成批量审查汇总"""
        successful = [r for r in results if r.get('status') == 'success']
        failed = [r for r in results if r.get('status') == 'error']
        
        summary = {
            'total_documents': len(results),
            'successful': len(successful),
            'failed': len(failed),
            'average_score': 0.0,
            'risk_distribution': {},
            'common_issues': []
        }
        
        if successful:
            scores = [r.get('overall_score', 0) for r in successful]
            summary['average_score'] = sum(scores) / len(scores)
            
            # 统计风险分布
            risk_counts = {}
            for result in successful:
                for risk in result.get('risk_items', []):
                    risk_type = risk.get('risk_type', 'unknown')
                    risk_counts[risk_type] = risk_counts.get(risk_type, 0) + 1
            
            summary['risk_distribution'] = risk_counts
            
            # 找出常见问题
            sorted_risks = sorted(risk_counts.items(), key=lambda x: x[1], reverse=True)
            summary['common_issues'] = [
                {
                    'risk_type': risk_type,
                    'risk_type_name': RISK_TYPES.get(risk_type, risk_type),
                    'count': count
                }
                for risk_type, count in sorted_risks[:5]
            ]
        
        return summary

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='Contract Review System - Inference',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # 模型参数
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--model_type', type=str, default='nli',
                        choices=['nli', 'review', 'multitask'],
                        help='Model type')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (auto, cpu, cuda, mps)')
    
    # 输入参数
    parser.add_argument('--input', type=str, default=None,
                        help='Input file path')
    parser.add_argument('--input_dir', type=str, default=None,
                        help='Input directory for batch processing')
    parser.add_argument('--text', type=str, default=None,
                        help='Direct text input')
    
    # 输出参数
    parser.add_argument('--output', type=str, default=None,
                        help='Output file path')
    parser.add_argument('--output_dir', type=str, default='./review_results',
                        help='Output directory for batch processing')
    parser.add_argument('--output_format', type=str, default='json',
                        choices=['json', 'html', 'markdown'],
                        help='Output format')
    
    # 模式参数
    parser.add_argument('--batch', action='store_true',
                        help='Batch processing mode')
    parser.add_argument('--compare', nargs=2, metavar=('FILE1', 'FILE2'),
                        help='Compare two contract versions')
    
    # 假设参数
    parser.add_argument('--hypotheses_file', type=str, default=None,
                        help='JSON file with custom hypotheses')
    
    # 其他参数
    parser.add_argument('--no_cache', action='store_true',
                        help='Disable caching')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose output')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 设置日志
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)
    
    # 加载自定义假设
    hypotheses = NDA_HYPOTHESES
    if args.hypotheses_file:
        with open(args.hypotheses_file, 'r', encoding='utf-8') as f:
            hypotheses = json.load(f)
    
    # 初始化审查器
    logger.info(f"Loading model from {args.model_path}")
    reviewer = ContractReviewer(
        model_path=args.model_path,
        model_type=args.model_type,
        device=args.device,
        use_cache=not args.no_cache
    )
    
    
    # 版本比较模式
    if args.compare:
        result = reviewer.compare_versions(args.compare[0], args.compare[1])
        
        output_path = args.output or 'comparison_result.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"Comparison result saved to: {output_path}")
        print(f"Overall similarity: {result['overall_similarity']:.2%}")
        print(f"Added clauses: {len(result['added_clauses'])}")
        print(f"Removed clauses: {len(result['removed_clauses'])}")
        print(f"Modified clauses: {len(result['modified_clauses'])}")
        return
    
    # 批量处理模式
    if args.batch and args.input_dir:
        input_dir = Path(args.input_dir)
        file_paths = list(input_dir.glob('*.pdf')) + \
                     list(input_dir.glob('*.docx')) + \
                     list(input_dir.glob('*.txt'))
        
        results = reviewer.batch_review(
            file_paths=[str(p) for p in file_paths],
            output_dir=args.output_dir,
            hypotheses=hypotheses
        )
        
        print(f"\nBatch review completed!")
        print(f"Total documents: {len(results)}")
        print(f"Successful: {sum(1 for r in results if r.get('status') == 'success')}")
        print(f"Failed: {sum(1 for r in results if r.get('status') == 'error')}")
        print(f"Results saved to: {args.output_dir}")
        return
    
    # 单文档处理
    if args.input or args.text:
        if args.input:
            result = reviewer.review_document(
                file_path=args.input,
                hypotheses=hypotheses,
                output_format=args.output_format
            )
        else:
            # 处理直接文本输入
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
                f.write(args.text)
                temp_path = f.name
            
            try:
                result = reviewer.review_document(
                    file_path=temp_path,
                    hypotheses=hypotheses,
                    output_format=args.output_format
                )
            finally:
                os.unlink(temp_path)
        
        # 输出结果
        if args.output_format == 'json':
            output_path = args.output or 'review_result.json'
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"Review result saved to: {output_path}")
        else:
            output_path = result.get('output_path', args.output)
            print(f"Review result saved to: {output_path}")
        
        # 打印摘要
        if isinstance(result, dict):
            print(f"\nOverall Score: {result.get('overall_score', 'N/A')}")
            print(f"Total Risks: {len(result.get('risk_items', []))}")
            print(f"Recommendations: {len(result.get('recommendations', []))}")
        
        return

if __name__ == '__main__':
    main()