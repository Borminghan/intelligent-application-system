import os
import re
import json
import logging
import hashlib
from typing import List, Dict, Tuple, Optional, Any, Union
from pathlib import Path
from dataclasses import dataclass, field
from collections import defaultdict
import difflib
import pickle
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# 文档解析相关
try:
    import fitz  # PyMuPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    
try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    import xml.etree.ElementTree as ET
    XML_AVAILABLE = True
except ImportError:
    XML_AVAILABLE = False

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# 数据类定义
@dataclass
class ContractClause:
    """合同条款数据类"""
    id: str
    text: str
    clause_type: str = 'unknown'
    start_pos: int = 0
    end_pos: int = 0
    risk_level: int = 0
    risk_types: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)


@dataclass
class ContractDocument:
    """合同文档数据类"""
    id: str
    file_name: str
    text: str
    clauses: List[ContractClause] = field(default_factory=list)
    spans: List[Tuple[int, int]] = field(default_factory=list)
    annotations: Dict = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)
    document_type: str = 'unknown'
    url: str = ''


@dataclass
class NLIExample:
    """NLI样本数据类"""
    id: str
    document_id: str
    hypothesis_id: str
    hypothesis: str
    context: str
    label: str
    evidence_spans: List[int] = field(default_factory=list)


@dataclass
class RiskItem:
    """风险项数据类"""
    risk_type: str
    risk_level: int  # 1-5
    description: str
    clause_text: str
    suggestion: str
    location: Tuple[int, int] = (0, 0)


@dataclass
class ReviewReport:
    """审查报告数据类"""
    document_id: str
    document_name: str
    review_date: str
    summary: str
    clause_analysis: List[Dict]
    risk_items: List[RiskItem]
    nli_results: List[Dict]
    recommendations: List[str]
    overall_score: float
    metadata: Dict = field(default_factory=dict)


#标签和假设定义

LABEL_MAP = {
    'Entailment': 0,
    'Contradiction': 1,
    'NotMentioned': 2
}

LABEL_MAP_REVERSE = {v: k for k, v in LABEL_MAP.items()}

NDA_HYPOTHESES = {
    'nda-1': 'All Confidentiality Information shall be expressly identified by the Disclosing Party.',
    'nda-2': 'Confidential Information shall only include technical information.',
    'nda-3': 'Confidential Information may include verbally conveyed information.',
    'nda-4': 'Confidential Information may include information acquired from a third party.',
    'nda-5': 'Confidential Information may include independently developed information.',
    'nda-6': 'Confidential Information may include publicly available information.',
    'nda-7': 'Confidential Information may include information already known to the Receiving Party.',
    'nda-8': 'The Receiving Party shall not use Confidential Information for purposes other than the Purpose.',
    'nda-9': 'The Receiving Party shall not disclose Confidential Information to third parties.',
    'nda-10': 'The Receiving Party shall not reverse engineer objects embodying Confidential Information.',
    'nda-11': 'The Receiving Party shall not disclose the fact that the Agreement was agreed or negotiated.',
    'nda-12': 'The Receiving Party shall not solicit employees of the Disclosing Party.',
    'nda-13': 'The Agreement shall not grant the Receiving Party any right to Confidential Information.',
    'nda-14': 'The Receiving Party shall destroy or return Confidential Information upon termination.',
    'nda-15': 'The Receiving Party shall notify the Disclosing Party of any unauthorized disclosure.',
    'nda-16': 'The Agreement shall survive termination.',
    'nda-17': 'The Receiving Party may share Confidential Information with its employees.',
    'nda-18': 'The Receiving Party may share Confidential Information with legal counsel.',
    'nda-19': 'The Receiving Party may share Confidential Information with subsidiaries.',
}

# 条款类型定义
CLAUSE_TYPES = {
    'payment': '付款条款',
    'termination': '终止条款',
    'confidentiality': '保密条款',
    'liability': '责任条款',
    'indemnification': '赔偿条款',
    'warranty': '保证条款',
    'force_majeure': '不可抗力',
    'dispute_resolution': '争议解决',
    'intellectual_property': '知识产权',
    'non_compete': '竞业禁止',
    'assignment': '转让条款',
    'amendment': '修改条款',
    'governing_law': '适用法律',
    'notice': '通知条款',
    'other': '其他'
}

# 风险类型定义
RISK_TYPES = {
    'ambiguous_terms': '模糊条款',
    'missing_clause': '缺失条款',
    'unfair_terms': '不公平条款',
    'compliance_issue': '合规问题',
    'liability_risk': '责任风险',
    'termination_risk': '终止风险',
    'payment_risk': '支付风险',
    'ip_risk': '知识产权风险',
    'confidentiality_risk': '保密风险',
    'jurisdiction_risk': '管辖权风险'
}
#文档解析函数

class DocumentParser:
    """文档解析器"""
    
    @staticmethod
    def parse_pdf(file_path: str) -> str:
        """解析PDF文件"""
        if not PDF_AVAILABLE:
            raise ImportError("PyMuPDF (fitz) is required for PDF parsing. Install with: pip install PyMuPDF")
        
        text = ""
        try:
            doc = fitz.open(file_path)
            for page in doc:
                text += page.get_text()
            doc.close()
        except Exception as e:
            logger.error(f"Error parsing PDF {file_path}: {e}")
            raise
        
        return text.strip()
    
    @staticmethod
    def parse_docx(file_path: str) -> str:
        """解析Word文档"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx is required for DOCX parsing. Install with: pip install python-docx")
        
        text = ""
        try:
            doc = DocxDocument(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        except Exception as e:
            logger.error(f"Error parsing DOCX {file_path}: {e}")
            raise
        
        return text.strip()
    
    @staticmethod
    def parse_txt(file_path: str, encoding: str = 'utf-8') -> str:
        """解析文本文件"""
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                text = f.read()
        except UnicodeDecodeError:
            # 尝试其他编码
            for enc in ['latin-1', 'gbk', 'gb2312']:
                try:
                    with open(file_path, 'r', encoding=enc) as f:
                        text = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise
        
        return text.strip()
    
    @staticmethod
    def parse_xml(file_path: str) -> str:
        """解析XML文件"""
        if not XML_AVAILABLE:
            raise ImportError("xml.etree.ElementTree is required for XML parsing")
        
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            # 提取所有文本内容
            texts = []
            for elem in root.iter():
                if elem.text:
                    texts.append(elem.text.strip())
                if elem.tail:
                    texts.append(elem.tail.strip())
            
            text = ' '.join(filter(None, texts))
        except Exception as e:
            logger.error(f"Error parsing XML {file_path}: {e}")
            raise
        
        return text.strip()
    
    @classmethod
    def parse(cls, file_path: str) -> str:
        """根据文件类型自动选择解析方法"""
        file_path = str(file_path)
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.pdf':
            return cls.parse_pdf(file_path)
        elif ext in ['.docx', '.doc']:
            return cls.parse_docx(file_path)
        elif ext == '.txt':
            return cls.parse_txt(file_path)
        elif ext == '.xml':
            return cls.parse_xml(file_path)
        else:
            # 尝试作为文本文件解析
            logger.warning(f"Unknown file type {ext}, trying to parse as text")
            return cls.parse_txt(file_path)


#数据集处理
class ContractNLIDataset(Dataset):
    """ContractNLI数据集"""
    
    def __init__(self, data_path: str, tokenizer, max_length: int = 512,
                 hypotheses: Dict[str, str] = None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.hypotheses = hypotheses or NDA_HYPOTHESES
        
        # 加载数据
        self.data = self._load_data(data_path)
        self.examples = self._create_examples()
        
        logger.info(f"Loaded {len(self.examples)} examples from {data_path}")
    
    def _load_data(self, data_path: str) -> List[Dict]:
        """加载JSON数据"""
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, dict) and 'documents' in data:
            return data['documents']
        elif isinstance(data, list):
            return data
        else:
            raise ValueError(f"Unexpected data format in {data_path}")
    
    def _create_examples(self) -> List[NLIExample]:
        """创建NLI样本"""
        examples = []
        
        for doc in self.data:
            doc_id = doc.get('id', '')
            text = doc.get('text', '')
            spans = doc.get('spans', [])
            annotation_sets = doc.get('annotation_sets', [])
            
            if not annotation_sets:
                continue
            
            annotations = annotation_sets[0].get('annotations', {})
            
            for hyp_id, hyp_text in self.hypotheses.items():
                if hyp_id in annotations:
                    ann = annotations[hyp_id]
                    label = ann.get('choice', 'NotMentioned')
                    evidence_spans = ann.get('spans', [])
                    
                    # 构建上下文（使用相关spans）
                    if evidence_spans and spans:
                        context_parts = []
                        for span_idx in evidence_spans:
                            if span_idx < len(spans):
                                start, end = spans[span_idx]
                                context_parts.append(text[start:end])
                        context = ' '.join(context_parts) if context_parts else text[:2000]
                    else:
                        context = text[:2000]
                    
                    example = NLIExample(
                        id=f"{doc_id}_{hyp_id}",
                        document_id=str(doc_id),
                        hypothesis_id=hyp_id,
                        hypothesis=hyp_text,
                        context=context,
                        label=label,
                        evidence_spans=evidence_spans
                    )
                    examples.append(example)
        
        return examples
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            example.hypothesis,
            example.context,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 获取标签
        label = LABEL_MAP.get(example.label, 2)
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'token_type_ids': encoding.get('token_type_ids', torch.zeros_like(encoding['input_ids'])).squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long),
            'example_id': example.id
        }


class ClauseDataset(Dataset):
    """条款分类数据集"""
    
    def __init__(self, clauses: List[ContractClause], tokenizer, max_length: int = 256):
        self.clauses = clauses
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        self.clause_type_to_id = {ct: i for i, ct in enumerate(CLAUSE_TYPES.keys())}
    
    def __len__(self):
        return len(self.clauses)
    
    def __getitem__(self, idx):
        clause = self.clauses[idx]
        
        encoding = self.tokenizer(
            clause.text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        label = self.clause_type_to_id.get(clause.clause_type, len(CLAUSE_TYPES) - 1)
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long),
            'clause_id': clause.id
        }


def create_dataloader(dataset: Dataset, batch_size: int = 16, shuffle: bool = True,
                      num_workers: int = 0) -> DataLoader:
    """创建DataLoader"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )


#文本处理函数
class TextProcessor:
    """文本处理器"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """清理文本"""
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\{\}\"\'\/\@\#\$\%\&\*\+\=]', '', text)
        return text.strip()
    
    @staticmethod
    def split_into_sentences(text: str) -> List[str]:
        """将文本分割成句子"""
        # 简单的句子分割
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    @staticmethod
    def split_into_paragraphs(text: str) -> List[str]:
        """将文本分割成段落"""
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    @staticmethod
    def extract_clauses(text: str) -> List[Tuple[str, int, int]]:
        """提取合同条款"""
        clauses = []
        
        # 匹配常见的条款模式
        patterns = [
            r'(\d+\.?\s*[A-Z][^.]*\.)',  # 数字编号条款
            r'(Article\s+\d+[^.]*\.)',    # Article条款
            r'(Section\s+\d+[^.]*\.)',    # Section条款
            r'(Clause\s+\d+[^.]*\.)',     # Clause条款
            r'(\([a-z]\)\s*[^.]*\.)',     # 字母编号条款
        ]
        
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                clauses.append((match.group(1), match.start(), match.end()))
        
        # 按位置排序
        clauses.sort(key=lambda x: x[1])
        
        return clauses
    
    @staticmethod
    def identify_clause_type(text: str) -> str:
        """识别条款类型（基于关键词）"""
        text_lower = text.lower()
        
        keyword_mapping = {
            'payment': ['payment', 'pay', 'fee', 'price', 'cost', 'invoice', 'compensation'],
            'termination': ['termination', 'terminate', 'cancel', 'end', 'expire'],
            'confidentiality': ['confidential', 'secret', 'non-disclosure', 'nda', 'proprietary'],
            'liability': ['liability', 'liable', 'responsible', 'responsibility'],
            'indemnification': ['indemnify', 'indemnification', 'hold harmless', 'defend'],
            'warranty': ['warranty', 'warrant', 'guarantee', 'represent'],
            'force_majeure': ['force majeure', 'act of god', 'unforeseeable', 'beyond control'],
            'dispute_resolution': ['dispute', 'arbitration', 'mediation', 'litigation', 'court'],
            'intellectual_property': ['intellectual property', 'patent', 'copyright', 'trademark', 'ip'],
            'non_compete': ['non-compete', 'non-solicitation', 'restrictive covenant'],
            'assignment': ['assignment', 'assign', 'transfer', 'delegate'],
            'amendment': ['amendment', 'modify', 'modification', 'change'],
            'governing_law': ['governing law', 'jurisdiction', 'applicable law', 'venue'],
            'notice': ['notice', 'notification', 'notify', 'written notice'],
        }
        
        for clause_type, keywords in keyword_mapping.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return clause_type
        
        return 'other'
    
    @staticmethod
    def extract_key_terms(text: str) -> List[str]:
        """提取关键术语"""
        key_terms = []
        text_lower = text.lower()
        
        # 法律术语关键词
        legal_terms = [
            'agreement', 'contract', 'party', 'parties', 'shall', 'must',
            'obligation', 'right', 'term', 'condition', 'provision',
            'clause', 'section', 'article', 'herein', 'thereof', 'hereby',
            'whereas', 'therefore', 'notwithstanding', 'pursuant',
            'confidential', 'proprietary', 'disclosure', 'termination',
            'liability', 'indemnification', 'warranty', 'representation',
            'intellectual property', 'governing law', 'jurisdiction',
            'arbitration', 'dispute', 'breach', 'remedy', 'damages',
            'force majeure', 'assignment', 'amendment', 'waiver',
            'notice', 'effective date', 'expiration', 'renewal',
            'non-disclosure', 'non-compete', 'non-solicitation'
        ]
        
        # 检查哪些术语出现在文本中
        for term in legal_terms:
            if term in text_lower:
                key_terms.append(term)
        
        # 提取金额
        money_pattern = r'\$[\d,]+(?:\.\d{2})?|\d+(?:,\d{3})*(?:\.\d{2})?\s*(?:dollars|USD|EUR|CNY|RMB)'
        money_matches = re.findall(money_pattern, text, re.IGNORECASE)
        key_terms.extend(money_matches[:5])
        
        # 提取时间期限
        time_pattern = r'\d+\s*(?:days?|months?|years?|weeks?)'
        time_matches = re.findall(time_pattern, text, re.IGNORECASE)
        key_terms.extend(time_matches[:5])
        
        # 提取百分比
        percent_pattern = r'\d+(?:\.\d+)?\s*%'
        percent_matches = re.findall(percent_pattern, text)
        key_terms.extend(percent_matches[:3])
        
        # 去重并返回
        key_terms = list(dict.fromkeys(key_terms))
        return key_terms[:20]
    
    @staticmethod
    def extract_parties(text: str) -> List[str]:
        """提取合同当事方"""
        parties = []
        
        # 常见模式
        patterns = [
            r'between\s+([A-Z][A-Za-z\s\.,]+?)(?:\s+and\s+|\s*\()',
            r'(?:Party|PARTY)\s*[AB12]?\s*[:\-]?\s*([A-Z][A-Za-z\s\.,]+)',
            r'(?:Disclosing|Receiving)\s+Party[:\s]+([A-Z][A-Za-z\s\.,]+)',
            r'"([A-Z][A-Za-z\s]+)"\s*(?:hereinafter|hereafter)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            parties.extend(matches)
        
        # 清理和去重
        parties = [p.strip().rstrip('.,') for p in parties if len(p.strip()) > 2]
        parties = list(dict.fromkeys(parties))
        
        return parties[:4]
    
    @staticmethod
    def extract_dates(text: str) -> List[str]:
        """提取日期"""
        date_patterns = [
            r'\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}',
            r'\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2}',
            r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}',
            r'\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}',
        ]
        
        dates = []
        for pattern in date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            dates.extend(matches)
        
        return list(dict.fromkeys(dates))[:10]
    
    @staticmethod
    def split_into_clauses(text: str) -> List[Dict]:
        """将文本分割成条款"""
        clauses = []
        
        # 按段落分割
        paragraphs = re.split(r'\n\s*\n', text)
        
        current_pos = 0
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if len(para) < 20:  # 跳过太短的段落
                current_pos += len(para) + 2
                continue
            
            clause_type = TextProcessor.identify_clause_type(para)
            
            clauses.append({
                'text': para,
                'clause_type': clause_type,
                'start_pos': current_pos,
                'end_pos': current_pos + len(para),
                'index': i
            })
            
            current_pos += len(para) + 2
        
        return clauses

#版本对比函数
class VersionComparator:
    """版本对比器"""
    
    @staticmethod
    def compare_texts(text1: str, text2: str) -> List[Dict]:
        """比较两个文本的差异"""
        differ = difflib.Differ()
        
        lines1 = text1.splitlines()
        lines2 = text2.splitlines()
        
        diff_result = list(differ.compare(lines1, lines2))
        
        changes = []
        for i, line in enumerate(diff_result):
            if line.startswith('+ '):
                changes.append({
                    'type': 'addition',
                    'line_number': i,
                    'content': line[2:],
                    'description': '新增内容'
                })
            elif line.startswith('- '):
                changes.append({
                    'type': 'deletion',
                    'line_number': i,
                    'content': line[2:],
                    'description': '删除内容'
                })
            elif line.startswith('? '):
                changes.append({
                    'type': 'modification',
                    'line_number': i,
                    'content': line[2:],
                    'description': '修改标记'
                })
        
        return changes
    
    @staticmethod
    def get_similarity_ratio(text1: str, text2: str) -> float:
        """计算两个文本的相似度"""
        return difflib.SequenceMatcher(None, text1, text2).ratio()
    
    @staticmethod
    def get_unified_diff(text1: str, text2: str, filename1: str = 'version1',
                         filename2: str = 'version2') -> str:
        """获取统一格式的差异"""
        lines1 = text1.splitlines(keepends=True)
        lines2 = text2.splitlines(keepends=True)
        
        diff = difflib.unified_diff(lines1, lines2, fromfile=filename1, tofile=filename2)
        return ''.join(diff)
    
    @staticmethod
    def get_html_diff(text1: str, text2: str) -> str:
        """获取HTML格式的差异（用于可视化）"""
        differ = difflib.HtmlDiff()
        
        lines1 = text1.splitlines()
        lines2 = text2.splitlines()
        
        return differ.make_file(lines1, lines2, fromdesc='版本1', todesc='版本2')
    
    @staticmethod
    def compare_clauses(clauses1: List[ContractClause], 
                        clauses2: List[ContractClause]) -> Dict:
        """比较两个版本的条款"""
        result = {
            'added': [],
            'removed': [],
            'modified': [],
            'unchanged': []
        }
        
        # 创建条款文本到条款的映射
        clauses1_dict = {c.text: c for c in clauses1}
        clauses2_dict = {c.text: c for c in clauses2}
        
        clauses1_texts = set(clauses1_dict.keys())
        clauses2_texts = set(clauses2_dict.keys())
        
        # 完全相同的条款
        unchanged = clauses1_texts & clauses2_texts
        for text in unchanged:
            result['unchanged'].append(clauses1_dict[text])
        
        # 新增的条款
        added = clauses2_texts - clauses1_texts
        for text in added:
            result['added'].append(clauses2_dict[text])
        
        # 删除的条款
        removed = clauses1_texts - clauses2_texts
        for text in removed:
            result['removed'].append(clauses1_dict[text])
        
        # 检测修改的条款（相似度高但不完全相同）
        for c1 in result['removed'][:]:
            for c2 in result['added'][:]:
                similarity = VersionComparator.get_similarity_ratio(c1.text, c2.text)
                if similarity > 0.7:  # 相似度阈值
                    result['modified'].append({
                        'old': c1,
                        'new': c2,
                        'similarity': similarity
                    })
                    result['removed'].remove(c1)
                    result['added'].remove(c2)
                    break
        
        return result

#风险检测
class RiskAnalyzer:
    """风险分析器"""
    
    # 风险关键词
    RISK_KEYWORDS = {
        'ambiguous_terms': [
            'reasonable', 'appropriate', 'adequate', 'substantial', 'material',
            'best efforts', 'good faith', 'as soon as possible', 'promptly',
            'may', 'might', 'could', 'generally', 'typically', 'usually'
        ],
        'unfair_terms': [
            'sole discretion', 'absolute discretion', 'without cause',
            'unilateral', 'at any time', 'without notice', 'waive all rights',
            'unlimited liability', 'perpetual', 'irrevocable'
        ],
        'liability_risk': [
            'unlimited liability', 'all damages', 'consequential damages',
            'punitive damages', 'indirect damages', 'lost profits',
            'no limitation', 'full responsibility'
        ],
        'termination_risk': [
            'immediate termination', 'without cause', 'at will',
            'automatic termination', 'no cure period', 'without notice'
        ],
        'confidentiality_risk': [
            'perpetual confidentiality', 'unlimited duration',
            'no exceptions', 'all information', 'any disclosure'
        ],
        'ip_risk': [
            'all intellectual property', 'work for hire', 'assign all rights',
            'waive moral rights', 'perpetual license', 'unlimited use'
        ],
        'payment_risk': [
            'no refund', 'non-refundable', 'advance payment', 'prepayment',
            'late payment penalty', 'interest on overdue', 'acceleration'
        ],
        'compliance_issue': [
            'notwithstanding any law', 'regardless of jurisdiction',
            'waive statutory rights', 'exclude mandatory provisions'
        ]
    }
    
    # 必要条款检查
    ESSENTIAL_CLAUSES = [
        'confidentiality',
        'termination',
        'liability',
        'governing_law',
        'dispute_resolution'
    ]

    def analyze_text(self, text: str) -> List[RiskItem]:
        """分析文本中的风险"""
        risks = []
        text_lower = text.lower()
        
        for risk_type, keywords in self.RISK_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    # 找到关键词位置
                    start = text_lower.find(keyword.lower())
                    end = start + len(keyword)
                    
                    # 提取上下文
                    context_start = max(0, start - 100)
                    context_end = min(len(text), end + 100)
                    context = text[context_start:context_end]
                    
                    risk = RiskItem(
                        risk_type=risk_type,
                        risk_level=self._calculate_risk_level(risk_type, keyword),
                        description=f"发现风险关键词: '{keyword}'",
                        clause_text=context,
                        suggestion=self._get_suggestion(risk_type, keyword),
                        location=(start, end)
                    )
                    risks.append(risk)
        
        return risks
    
    def _calculate_risk_level(self, risk_type: str, keyword: str) -> int:
        """计算风险等级 (1-5)"""
        high_risk_keywords = [
            'unlimited liability', 'sole discretion', 'waive all rights',
            'perpetual', 'irrevocable', 'no limitation'
        ]
        
        medium_risk_keywords = [
            'without notice', 'immediate termination', 'at will',
            'consequential damages', 'punitive damages'
        ]
        
        if keyword.lower() in [k.lower() for k in high_risk_keywords]:
            return 5
        elif keyword.lower() in [k.lower() for k in medium_risk_keywords]:
            return 4
        elif risk_type in ['unfair_terms', 'liability_risk']:
            return 3
        else:
            return 2
    
    def _get_suggestion(self, risk_type: str, keyword: str) -> str:
        """获取修改建议"""
        suggestions = {
            'ambiguous_terms': f"建议将'{keyword}'替换为更具体、可量化的表述",
            'unfair_terms': f"'{keyword}'可能构成不公平条款，建议修改为更平衡的表述",
            'liability_risk': f"建议对'{keyword}'相关的责任进行合理限制",
            'termination_risk': f"建议增加合理的通知期限和补救机会",
            'confidentiality_risk': f"建议明确保密期限和例外情况",
            'ip_risk': f"建议明确知识产权的范围和限制",
            'payment_risk': f"建议明确付款条件和争议解决机制",
            'compliance_issue': f"'{keyword}'可能与强制性法律规定冲突，建议法律审查"
        }

        return suggestions.get(risk_type, f"建议对'{keyword}'相关条款进行审查")
    
    def check_missing_clauses(self, clauses: List[ContractClause]) -> List[str]:
        """检查缺失的必要条款"""
        existing_types = set(c.clause_type for c in clauses)
        missing = []
        
        for essential in self.ESSENTIAL_CLAUSES:
            if essential not in existing_types:
                missing.append(essential)
        
        return missing
    
    def get_overall_risk_score(self, risks: List[RiskItem]) -> float:
        """计算整体风险评分 (0-100, 越低越好)"""
        if not risks:
            return 0.0
        
        total_score = sum(r.risk_level for r in risks)
        max_possible = len(risks) * 5
        
        return (total_score / max_possible) * 100
    
    def categorize_risks(self, risks: List[RiskItem]) -> Dict[str, List[RiskItem]]:
        """按类型分类风险"""
        categorized = defaultdict(list)
        
        for risk in risks:
            categorized[risk.risk_type].append(risk)
        
        return dict(categorized)
    
    def generate_risk_summary(self, risks: List[RiskItem]) -> str:
        """生成风险摘要"""
        if not risks:
            return "未发现明显风险点。"
        
        categorized = self.categorize_risks(risks)
        
        summary_parts = [f"共发现 {len(risks)} 个潜在风险点：\n"]
        
        for risk_type, risk_list in categorized.items():
            risk_name = RISK_TYPES.get(risk_type, risk_type)
            high_risks = [r for r in risk_list if r.risk_level >= 4]
            
            summary_parts.append(f"- {risk_name}: {len(risk_list)} 个")
            if high_risks:
                summary_parts.append(f"  (其中 {len(high_risks)} 个高风险)")
        
        overall_score = self.get_overall_risk_score(risks)
        summary_parts.append(f"\n整体风险评分: {overall_score:.1f}/100")
        
        if overall_score > 70:
            summary_parts.append("风险等级: 高 - 建议重点审查")
        elif overall_score > 40:
            summary_parts.append("风险等级: 中 - 建议关注")
        else:
            summary_parts.append("风险等级: 低 - 风险可控")
        
        return '\n'.join(summary_parts)


#报告生成相关
class ReportGenerator:
    """审查报告生成器"""
    
    def __init__(self):
        self.risk_analyzer = RiskAnalyzer()
    
    def generate_report(self, document: ContractDocument, 
                        nli_results: List[Dict],
                        clause_analysis: List[Dict],
                        risks: List[RiskItem]) -> ReviewReport:
        # 生成摘要
        summary = self._generate_summary(document, nli_results, clause_analysis, risks)
        # 生成建议
        recommendations = self._generate_recommendations(risks, clause_analysis)
        # 计算整体评分
        overall_score = self._calculate_overall_score(nli_results, risks)
        
        report = ReviewReport(
            document_id=document.id,
            document_name=document.file_name,
            review_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            summary=summary,
            clause_analysis=clause_analysis,
            risk_items=risks,
            nli_results=nli_results,
            recommendations=recommendations,
            overall_score=overall_score,
            metadata={
                'document_type': document.document_type,
                'total_clauses': len(document.clauses),
                'total_risks': len(risks)
            }
        )
        
        return report
    
    def _generate_summary(self, document: ContractDocument,
                          nli_results: List[Dict],
                          clause_analysis: List[Dict],
                          risks: List[RiskItem]) -> str:
        """生成报告摘要"""
        summary_parts = []
        
        summary_parts.append(f"合同文档: {document.file_name}")
        summary_parts.append(f"文档类型: {document.document_type}")
        summary_parts.append(f"审查时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        summary_parts.append("")
        
        # NLI分析摘要
        if nli_results:
            entailment_count = sum(1 for r in nli_results if r.get('prediction') == 'Entailment')
            contradiction_count = sum(1 for r in nli_results if r.get('prediction') == 'Contradiction')
            not_mentioned_count = sum(1 for r in nli_results if r.get('prediction') == 'NotMentioned')
            
            summary_parts.append("【条款蕴含分析】")
            summary_parts.append(f"- 明确包含的条款: {entailment_count} 项")

            summary_parts.append(f"- 明确排除的条款: {contradiction_count} 项")
            summary_parts.append(f"- 未提及的条款: {not_mentioned_count} 项")
            summary_parts.append("")
        
        # 条款分析摘要
        if clause_analysis:
            summary_parts.append("【条款类型分布】")
            clause_type_counts = defaultdict(int)
            for analysis in clause_analysis:
                clause_type_counts[analysis.get('clause_type', 'unknown')] += 1
            
            for clause_type, count in clause_type_counts.items():
                type_name = CLAUSE_TYPES.get(clause_type, clause_type)
                summary_parts.append(f"- {type_name}: {count} 条")
            summary_parts.append("")
        
        # 风险摘要
        if risks:
            summary_parts.append("【风险分析】")
            summary_parts.append(self.risk_analyzer.generate_risk_summary(risks))
        else:
            summary_parts.append("【风险分析】")
            summary_parts.append("未发现明显风险点。")
        
        return '\n'.join(summary_parts)
    
    def _generate_recommendations(self, risks: List[RiskItem],
                                   clause_analysis: List[Dict]) -> List[str]:
        """生成修改建议"""
        recommendations = []
        
        # 基于风险生成建议
        high_risks = [r for r in risks if r.risk_level >= 4]
        for risk in high_risks:
            recommendations.append(f"【高优先级】{risk.suggestion}")
        
        medium_risks = [r for r in risks if 2 <= r.risk_level < 4]
        for risk in medium_risks[:5]:  # 限制数量
            recommendations.append(f"【中优先级】{risk.suggestion}")
        
        # 检查缺失条款
        existing_types = set(a.get('clause_type') for a in clause_analysis)
        for essential in RiskAnalyzer.ESSENTIAL_CLAUSES:
            if essential not in existing_types:
                type_name = CLAUSE_TYPES.get(essential, essential)
                recommendations.append(f"【建议添加】合同缺少{type_name}，建议补充相关条款")
        
        # 通用建议
        if not recommendations:
            recommendations.append("合同条款较为完整，建议定期审查更新")
        
        return recommendations
    
    def _calculate_overall_score(self, nli_results: List[Dict],
                                  risks: List[RiskItem]) -> float:
        score = 100.0
        # 风险扣分
        for risk in risks:
            if risk.risk_level >= 4:
                score -= 5
            elif risk.risk_level >= 2:
                score -= 2
            else:
                score -= 1
        # NLI结果扣分
        for result in nli_results:
            if result.get('prediction') == 'Contradiction':
                score -= 3
            elif result.get('prediction') == 'NotMentioned':
                score -= 1
        
        return max(0.0, min(100.0, score))
    
    def export_to_json(self, report: ReviewReport, file_path: str):
        """导出报告为JSON格式"""
        report_dict = {
            'document_id': report.document_id,
            'document_name': report.document_name,
            'review_date': report.review_date,
            'summary': report.summary,
            'clause_analysis': report.clause_analysis,
            'risk_items': [
                {
                    'risk_type': r.risk_type,
                    'risk_level': r.risk_level,
                    'description': r.description,
                    'clause_text': r.clause_text,
                    'suggestion': r.suggestion,
                    'location': r.location
                }
                for r in report.risk_items
            ],
            'nli_results': report.nli_results,
            'recommendations': report.recommendations,
            'overall_score': report.overall_score,
            'metadata': report.metadata
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(report_dict, f, ensure_ascii=False, indent=2)
    
#缓存和性能优化
class CacheManager:
    """缓存管理器"""
    
    def __init__(self, cache_dir: str = '.cache'):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.memory_cache = {}
    
    def _get_cache_key(self, data: Any) -> str:
        """生成缓存键"""
        if isinstance(data, str):
            content = data
        else:
            content = json.dumps(data, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存"""
        # 先检查内存缓存
        if key in self.memory_cache:
            return self.memory_cache[key]
        
        # 检查文件缓存
        cache_file = self.cache_dir / f"{key}.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    data = pickle.load(f)
                self.memory_cache[key] = data
                return data
            except Exception as e:
                logger.warning(f"Failed to load cache {key}: {e}")
        
        return None
    
    def set(self, key: str, value: Any, persist: bool = True):
        """设置缓存"""
        self.memory_cache[key] = value
        
        if persist:
            cache_file = self.cache_dir / f"{key}.pkl"
            try:
                with open(cache_file, 'wb') as f:
                    pickle.dump(value, f)
            except Exception as e:
                logger.warning(f"Failed to save cache {key}: {e}")
    
    def delete(self, key: str):
        """删除缓存"""
        if key in self.memory_cache:
            del self.memory_cache[key]
        
        cache_file = self.cache_dir / f"{key}.pkl"
        if cache_file.exists():
            cache_file.unlink()
    
    def clear(self):
        """清空所有缓存"""
        self.memory_cache.clear()
        
        for cache_file in self.cache_dir.glob("*.pkl"):
            cache_file.unlink()
    
    def get_or_compute(self, key: str, compute_fn, *args, **kwargs) -> Any:
        """获取缓存或计算"""
        cached = self.get(key)
        if cached is not None:
            return cached
        
        result = compute_fn(*args, **kwargs)
        self.set(key, result)
        return result

#评估指标
class MetricsCalculator:
    """评估指标计算器"""
    
    @staticmethod
    def accuracy(predictions: List, labels: List) -> float:
        """计算准确率"""
        if len(predictions) != len(labels):
            raise ValueError("Predictions and labels must have the same length")
        
        correct = sum(p == l for p, l in zip(predictions, labels))
        return correct / len(predictions) if predictions else 0.0
    
    @staticmethod
    def precision_recall_f1(predictions: List, labels: List, 
                            average: str = 'macro') -> Dict[str, float]:
        """计算精确率、召回率和F1分数"""
        from collections import Counter
        
        # 获取所有类别
        all_classes = set(predictions) | set(labels)
        
        metrics_per_class = {}
        
        for cls in all_classes:
            tp = sum(1 for p, l in zip(predictions, labels) if p == cls and l == cls)
            fp = sum(1 for p, l in zip(predictions, labels) if p == cls and l != cls)
            fn = sum(1 for p, l in zip(predictions, labels) if p != cls and l == cls)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            metrics_per_class[cls] = {
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        
        if average == 'macro':
            avg_precision = np.mean([m['precision'] for m in metrics_per_class.values()])
            avg_recall = np.mean([m['recall'] for m in metrics_per_class.values()])
            avg_f1 = np.mean([m['f1'] for m in metrics_per_class.values()])
        elif average == 'micro':
            total_tp = sum(sum(1 for p, l in zip(predictions, labels) if p == cls and l == cls) 
                          for cls in all_classes)
            total_fp = sum(sum(1 for p, l in zip(predictions, labels) if p == cls and l != cls) 
                          for cls in all_classes)
            total_fn = sum(sum(1 for p, l in zip(predictions, labels) if p != cls and l == cls) 
                          for cls in all_classes)
            
            avg_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            avg_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            avg_f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall) if (avg_precision + avg_recall) > 0 else 0.0
        else:
            raise ValueError(f"Unknown average type: {average}")
        
        return {
            'precision': avg_precision,
            'recall': avg_recall,
            'f1': avg_f1,
            'per_class': metrics_per_class
        }
    
    @staticmethod
    def confusion_matrix(predictions: List, labels: List) -> Dict:
        """计算混淆矩阵"""
        all_classes = sorted(set(predictions) | set(labels))
        class_to_idx = {cls: i for i, cls in enumerate(all_classes)}
        
        matrix = [[0] * len(all_classes) for _ in range(len(all_classes))]
        
        for pred, label in zip(predictions, labels):
            matrix[class_to_idx[label]][class_to_idx[pred]] += 1
        
        return {
            'matrix': matrix,
            'classes': all_classes
        }


#辅助函数
def setup_logging(log_file: str = None, level: int = logging.INFO):
    """设置日志"""
    handlers = [logging.StreamHandler()]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def set_seed(seed: int = 42):
    """设置随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """获取可用设备"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def count_parameters(model: torch.nn.Module) -> int:
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model, optimizer, epoch, loss, path):
    """保存检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)


def load_checkpoint(model, optimizer, path, device='cpu'):
    """加载检查点"""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']
