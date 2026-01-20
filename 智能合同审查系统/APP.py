import sys
import os
import json
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from datetime import datetime
from difflib import SequenceMatcher

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit, QFileDialog, QProgressBar,
    QTabWidget, QTableWidget, QTableWidgetItem, QMessageBox,
    QComboBox, QGroupBox, QSplitter, QHeaderView, QStatusBar,
    QRadioButton, QButtonGroup, QFrame, QScrollArea, QGridLayout
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QPalette

# PDF生成
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# 导入审查模块
from inference import ContractReviewer
from utils import NDA_HYPOTHESES

def register_chinese_font():
    """注册中文字体"""
    font_paths = [
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    
    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                pdfmetrics.registerFont(TTFont('ChineseFont', font_path))
                return 'ChineseFont'
            except:
                continue
    
    return 'Helvetica'


CHINESE_FONT = register_chinese_font()


class ReviewThread(QThread):
    """审查线程"""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)
    
    def __init__(self, reviewer: ContractReviewer, file_path: str, hypotheses: dict):
        super().__init__()
        self.reviewer = reviewer
        self.file_path = file_path
        self.hypotheses = hypotheses
    
    def run(self):
        try:
            self.progress.emit("正在解析文档...")
            result = self.reviewer.review_document(
                file_path=self.file_path,
                hypotheses=self.hypotheses,
                output_format='json'
            )
            
            # 检查返回结果
            if result is None:
                self.error.emit("审查返回结果为空，请检查文档格式或模型配置")
                return
            
            if not isinstance(result, dict):
                self.error.emit(f"审查返回结果类型错误: {type(result)}")
                return
            
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class CompareThread(QThread):
    """对比审查线程"""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)
    
    def __init__(self, reviewer: ContractReviewer, file_path1: str, file_path2: str, hypotheses: dict):
        super().__init__()
        self.reviewer = reviewer
        self.file_path1 = file_path1
        self.file_path2 = file_path2
        self.hypotheses = hypotheses
    
    def run(self):
        try:
            # 审查版本1
            self.progress.emit("正在审查版本1...")
            result1 = self.reviewer.review_document(
                file_path=self.file_path1,
                hypotheses=self.hypotheses,
                output_format='json'
            )
            
            if result1 is None:
                self.error.emit("版本1审查返回结果为空")
                return
            
            # 审查版本2
            self.progress.emit("正在审查版本2...")
            result2 = self.reviewer.review_document(
                file_path=self.file_path2,
                hypotheses=self.hypotheses,
                output_format='json'
            )
            
            if result2 is None:
                self.error.emit("版本2审查返回结果为空")
                return
            
            # 进行对比分析
            self.progress.emit("正在进行对比分析...")
            compare_result = self._compare_results(result1, result2)
            
            self.finished.emit(compare_result)
        except Exception as e:
            self.error.emit(str(e))
    
    def _compare_results(self, result1: dict, result2: dict) -> dict:
        """对比两个审查结果"""
        compare_result = {
            'mode': 'compare',
            'version1': {
                'file_name': Path(self.file_path1).name,
                'result': result1
            },
            'version2': {
                'file_name': Path(self.file_path2).name,
                'result': result2
            },
            'comparison': {
                'score_change': result2.get('overall_score', 0) - result1.get('overall_score', 0),
                'risk_changes': self._compare_risks(
                    result1.get('risk_items', []),
                    result2.get('risk_items', [])
                ),
                'clause_changes': self._compare_clauses(
                    result1.get('clause_analysis', []),
                    result2.get('clause_analysis', [])
                ),
                'nli_changes': self._compare_nli(
                    result1.get('nli_results', []),
                    result2.get('nli_results', [])
                )
            },
            'review_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # 生成对比摘要
        compare_result['comparison']['summary'] = self._generate_comparison_summary(compare_result)
        
        return compare_result
    
    def _compare_risks(self, risks1: list, risks2: list) -> dict:
        """对比风险项"""
        risks1_types = {r.get('risk_type', ''): r for r in risks1}
        risks2_types = {r.get('risk_type', ''): r for r in risks2}
        
        all_types = set(risks1_types.keys()) | set(risks2_types.keys())
        
        added = []
        removed = []
        changed = []
        unchanged = []
        
        for risk_type in all_types:
            r1 = risks1_types.get(risk_type)
            r2 = risks2_types.get(risk_type)
            
            if r1 is None and r2 is not None:
                added.append({'risk': r2, 'change_type': 'added'})
            elif r1 is not None and r2 is None:
                removed.append({'risk': r1, 'change_type': 'removed'})
            elif r1 is not None and r2 is not None:
                level1 = r1.get('risk_level', 0)
                level2 = r2.get('risk_level', 0)
                if level1 != level2:
                    changed.append({
                        'risk_type': risk_type,
                        'old_level': level1,
                        'new_level': level2,
                        'old_risk': r1,
                        'new_risk': r2,
                        'change_type': 'increased' if level2 > level1 else 'decreased'
                    })
                else:
                    unchanged.append({'risk': r2, 'change_type': 'unchanged'})
        
        return {
            'added': added,
            'removed': removed,
            'changed': changed,
            'unchanged': unchanged,
            'total_v1': len(risks1),
            'total_v2': len(risks2)
        }
    
    def _compare_clauses(self, clauses1: list, clauses2: list) -> dict:
        """对比条款"""
        clauses1_types = {c.get('clause_type', ''): c for c in clauses1}
        clauses2_types = {c.get('clause_type', ''): c for c in clauses2}
        
        all_types = set(clauses1_types.keys()) | set(clauses2_types.keys())
        
        added = []
        removed = []
        modified = []
        unchanged = []
        
        for clause_type in all_types:
            c1 = clauses1_types.get(clause_type)
            c2 = clauses2_types.get(clause_type)
            
            if c1 is None and c2 is not None:
                added.append({'clause': c2, 'change_type': 'added'})
            elif c1 is not None and c2 is None:
                removed.append({'clause': c1, 'change_type': 'removed'})
            elif c1 is not None and c2 is not None:
                text1 = c1.get('text_preview', '')
                text2 = c2.get('text_preview', '')
                similarity = SequenceMatcher(None, text1, text2).ratio()
                
                if similarity < 0.9:  # 相似度低于90%认为有修改
                    modified.append({
                        'clause_type': clause_type,
                        'old_clause': c1,
                        'new_clause': c2,
                        'similarity': similarity,
                        'change_type': 'modified'
                    })
                else:
                    unchanged.append({'clause': c2, 'change_type': 'unchanged'})
        
        return {
            'added': added,
            'removed': removed,
            'modified': modified,
            'unchanged': unchanged,
            'total_v1': len(clauses1),
            'total_v2': len(clauses2)
        }
    
    def _compare_nli(self, nli1: list, nli2: list) -> dict:
        """对比NLI结果"""
        nli1_dict = {n.get('hypothesis_id', ''): n for n in nli1}
        nli2_dict = {n.get('hypothesis_id', ''): n for n in nli2}
        
        all_ids = set(nli1_dict.keys()) | set(nli2_dict.keys())
        
        changed = []
        unchanged = []
        
        for hyp_id in all_ids:
            n1 = nli1_dict.get(hyp_id)
            n2 = nli2_dict.get(hyp_id)
            
            if n1 is not None and n2 is not None:
                pred1 = n1.get('prediction', '')
                pred2 = n2.get('prediction', '')
                
                if pred1 != pred2:
                    changed.append({
                        'hypothesis_id': hyp_id,
                        'hypothesis': n1.get('hypothesis', ''),
                        'old_prediction': pred1,
                        'new_prediction': pred2,
                        'old_confidence': n1.get('confidence', 0),
                        'new_confidence': n2.get('confidence', 0)
                    })
                else:
                    unchanged.append({
                        'hypothesis_id': hyp_id,
                        'prediction': pred2
                    })
        
        return {
            'changed': changed,
            'unchanged': unchanged,
            'total_changed': len(changed),
            'total_unchanged': len(unchanged)
        }
    
    def _generate_comparison_summary(self, compare_result: dict) -> str:
        """生成对比摘要"""
        v1_name = compare_result['version1']['file_name']
        v2_name = compare_result['version2']['file_name']
        score_change = compare_result['comparison']['score_change']
        risk_changes = compare_result['comparison']['risk_changes']
        clause_changes = compare_result['comparison']['clause_changes']
        nli_changes = compare_result['comparison']['nli_changes']
        
        summary_parts = []
        
        # 评分变化
        if score_change > 0:
            summary_parts.append(f"整体评分提升了 {score_change:.1f} 分")
        elif score_change < 0:
            summary_parts.append(f"整体评分下降了 {abs(score_change):.1f} 分")
        else:
            summary_parts.append("整体评分保持不变")
        
        # 风险变化
        risk_added = len(risk_changes['added'])
        risk_removed = len(risk_changes['removed'])
        risk_changed = len(risk_changes['changed'])
        
        if risk_added > 0:
            summary_parts.append(f"新增 {risk_added} 项风险")
        if risk_removed > 0:
            summary_parts.append(f"消除 {risk_removed} 项风险")
        if risk_changed > 0:
            increased = sum(1 for r in risk_changes['changed'] if r['change_type'] == 'increased')
            decreased = risk_changed - increased
            if increased > 0:
                summary_parts.append(f"{increased} 项风险等级上升")
            if decreased > 0:
                summary_parts.append(f"{decreased} 项风险等级下降")
        
        # 条款变化
        clause_added = len(clause_changes['added'])
        clause_removed = len(clause_changes['removed'])
        clause_modified = len(clause_changes['modified'])
        
        if clause_added > 0:
            summary_parts.append(f"新增 {clause_added} 个条款")
        if clause_removed > 0:
            summary_parts.append(f"删除 {clause_removed} 个条款")
        if clause_modified > 0:
            summary_parts.append(f"修改 {clause_modified} 个条款")
        
        # NLI变化
        nli_changed = nli_changes['total_changed']
        if nli_changed > 0:
            summary_parts.append(f"{nli_changed} 项NLI判断结果发生变化")
        
        return "；".join(summary_parts) + "。"


class PDFReportGenerator:
    """PDF报告生成器"""
    
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._setup_styles()
    
    def _setup_styles(self):
        """设置自定义样式"""
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            fontName=CHINESE_FONT,
            fontSize=24,
            leading=30,
            alignment=1,
            spaceAfter=30,
            textColor=colors.HexColor('#333333')
        ))
        
        self.styles.add(ParagraphStyle(
            name='CustomHeading',
            fontName=CHINESE_FONT,
            fontSize=14,
            leading=18,
            spaceBefore=20,
            spaceAfter=10,
            textColor=colors.HexColor('#667eea')
        ))
        
        self.styles.add(ParagraphStyle(
            name='CustomSubHeading',
            fontName=CHINESE_FONT,
            fontSize=12,
            leading=16,
            spaceBefore=15,
            spaceAfter=8,
            textColor=colors.HexColor('#333333')
        ))
        
        self.styles.add(ParagraphStyle(
            name='CustomBody',
            fontName=CHINESE_FONT,
            fontSize=10,
            leading=14,
            spaceAfter=8,
            textColor=colors.HexColor('#333333')
        ))
        
        self.styles.add(ParagraphStyle(
            name='ChangeAdded',
            fontName=CHINESE_FONT,
            fontSize=10,
            leading=14,
            spaceAfter=6,
            textColor=colors.HexColor('#27ae60')
        ))
        
        self.styles.add(ParagraphStyle(
            name='ChangeRemoved',
            fontName=CHINESE_FONT,
            fontSize=10,
            leading=14,
            spaceAfter=6,
            textColor=colors.HexColor('#e74c3c')
        ))
        
        self.styles.add(ParagraphStyle(
            name='ChangeModified',
            fontName=CHINESE_FONT,
            fontSize=10,
            leading=14,
            spaceAfter=6,
            textColor=colors.HexColor('#f39c12')
        ))
    
    def generate(self, result: dict, output_path: str):
        """生成PDF报告（单文档）"""
        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )
        
        story = []
        
        # 标题
        story.append(Paragraph("合同审查报告", self.styles['CustomTitle']))
        story.append(Spacer(1, 0.5*cm))
        
        # 基本信息
        doc_name = result.get('document_name', '未知文档')
        review_date = result.get('review_date', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        
        info_data = [
            ['文档名称:', doc_name],
            ['审查时间:', review_date],
        ]
        info_table = Table(info_data, colWidths=[3*cm, 12*cm])
        info_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#666666')),
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 1*cm))
        
        # 整体评分
        story.append(Paragraph("整体评分", self.styles['CustomHeading']))
        
        score = result.get('overall_score', 0)
        if score >= 70:
            score_color = colors.HexColor('#27ae60')
            score_text = "风险较低"
        elif score >= 40:
            score_color = colors.HexColor('#f39c12')
            score_text = "存在一定风险"
        else:
            score_color = colors.HexColor('#e74c3c')
            score_text = "风险较高"
        
        score_style = ParagraphStyle(
            name='ScoreDisplay',
            fontName=CHINESE_FONT,
            fontSize=48,
            leading=60,
            alignment=1,
            textColor=score_color
        )
        story.append(Paragraph(f"{score:.0f}/100", score_style))
        story.append(Paragraph(score_text, ParagraphStyle(
            name='ScoreDesc',
            fontName=CHINESE_FONT,
            fontSize=14,
            alignment=1,
            textColor=score_color
        )))
        story.append(Spacer(1, 0.5*cm))
        
        # 审查摘要
        story.append(Paragraph("审查摘要", self.styles['CustomHeading']))
        summary = result.get('summary', '无摘要信息')
        story.append(Paragraph(summary, self.styles['CustomBody']))
        story.append(Spacer(1, 0.5*cm))
        
        # NLI分析结果
        nli_results = result.get('nli_results', [])
        if nli_results:
            story.append(Paragraph(f"NLI分析结果 ({len(nli_results)}项)", self.styles['CustomHeading']))
            
            nli_data = [['假设ID', '假设内容', '结果', '置信度']]
            for nli in nli_results:
                hypothesis_text = nli.get('hypothesis', '')
                if len(hypothesis_text) > 50:
                    hypothesis_text = hypothesis_text[:50] + '...'
                nli_data.append([
                    nli.get('hypothesis_id', ''),
                    hypothesis_text,
                    nli.get('prediction', ''),
                    f"{nli.get('confidence', 0):.1%}"
                ])
            
            nli_table = Table(nli_data, colWidths=[2*cm, 8*cm, 3*cm, 2*cm])
            nli_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('ALIGN', (1, 1), (1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dddddd')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f9f9f9')]),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(nli_table)
            story.append(Spacer(1, 0.5*cm))
        
        # 风险检测结果
        risk_items = result.get('risk_items', [])
        if risk_items:
            story.append(Paragraph(f"风险检测结果 ({len(risk_items)}项)", self.styles['CustomHeading']))
            
            risk_data = [['风险类型', '等级', '描述', '建议']]
            for risk in risk_items:
                level = risk.get('risk_level', 0)
                level_str = '★' * level + '☆' * (5 - level)
                desc = risk.get('description', '')
                if len(desc) > 40:
                    desc = desc[:40] + '...'
                suggestion = risk.get('suggestion', '')
                if len(suggestion) > 40:
                    suggestion = suggestion[:40] + '...'
                risk_data.append([
                    risk.get('risk_type_name', risk.get('risk_type', '')),
                    level_str,
                    desc,
                    suggestion
                ])
            
            risk_table = Table(risk_data, colWidths=[3*cm, 2.5*cm, 5*cm, 5*cm])
            risk_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e74c3c')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('ALIGN', (2, 1), (3, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dddddd')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#fff5f5')]),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(risk_table)
            story.append(Spacer(1, 0.5*cm))
        
        # 条款分析
        clause_analysis = result.get('clause_analysis', [])
        if clause_analysis:
            story.append(Paragraph(f"条款分析 ({len(clause_analysis)}项)", self.styles['CustomHeading']))
            
            clause_data = [['条款类型', '内容预览', '完整性', '置信度']]
            for clause in clause_analysis:
                text_preview = clause.get('text_preview', '')
                if len(text_preview) > 50:
                    text_preview = text_preview[:50] + '...'
                completeness = clause.get('completeness', {})
                is_complete = completeness.get('is_complete', True)
                clause_data.append([
                    clause.get('clause_type_name', clause.get('clause_type', '')),
                    text_preview,
                    '完整' if is_complete else '不完整',
                    f"{clause.get('confidence', 0):.1%}"
                ])
            
            clause_table = Table(clause_data, colWidths=[3*cm, 8*cm, 2*cm, 2*cm])
            clause_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#27ae60')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('ALIGN', (1, 1), (1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dddddd')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5fff5')]),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(clause_table)
            story.append(Spacer(1, 0.5*cm))
        
        # 改进建议
        recommendations = result.get('recommendations', [])
        if recommendations:
            story.append(Paragraph("改进建议", self.styles['CustomHeading']))
            for i, rec in enumerate(recommendations, 1):
                story.append(Paragraph(f"{i}. {rec}", self.styles['CustomBody']))
        
        # 页脚
        story.append(Spacer(1, 1*cm))
        story.append(Paragraph(
            "—— 本报告由智能合同审查系统自动生成 ——",
            ParagraphStyle(
                name='Footer',
                fontName=CHINESE_FONT,
                fontSize=8,
                alignment=1,
                textColor=colors.HexColor('#999999')
            )
        ))
        
        doc.build(story)
    
    def generate_compare_report(self, result: dict, output_path: str):
        """生成对比PDF报告"""
        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )
        
        story = []
        
        # 标题
        story.append(Paragraph("合同版本对比报告", self.styles['CustomTitle']))
        story.append(Spacer(1, 0.5*cm))
        
        # 基本信息
        v1_name = result['version1']['file_name']
        v2_name = result['version2']['file_name']
        review_date = result.get('review_date', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        
        info_data = [
            ['版本1文档:', v1_name],
            ['版本2文档:', v2_name],
            ['对比时间:', review_date],
        ]
        info_table = Table(info_data, colWidths=[3*cm, 12*cm])
        info_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#666666')),
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 1*cm))
        
        # 评分对比
        story.append(Paragraph("评分对比", self.styles['CustomHeading']))
        
        score1 = result['version1']['result'].get('overall_score', 0)
        score2 = result['version2']['result'].get('overall_score', 0)
        score_change = result['comparison']['score_change']
        
        # 评分对比表格
        score_data = [
            ['', '版本1', '版本2', '变化'],
            ['整体评分', f"{score1:.0f}", f"{score2:.0f}", 
             f"+{score_change:.1f}" if score_change > 0 else f"{score_change:.1f}"]
        ]
        
        score_table = Table(score_data, colWidths=[4*cm, 4*cm, 4*cm, 3*cm])
        score_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dddddd')),
            ('TOPPADDING', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
        ]))
        story.append(score_table)
        story.append(Spacer(1, 0.5*cm))
        
        # 变化趋势说明
        if score_change > 0:
            trend_text = f"评分提升 {score_change:.1f} 分，合同风险有所降低"
            trend_color = colors.HexColor('#27ae60')
        elif score_change < 0:
            trend_text = f"评分下降 {abs(score_change):.1f} 分，合同风险有所增加"
            trend_color = colors.HexColor('#e74c3c')
        else:
            trend_text = "评分保持不变"
            trend_color = colors.HexColor('#666666')
        
        story.append(Paragraph(trend_text, ParagraphStyle(
            name='TrendText',
            fontName=CHINESE_FONT,
            fontSize=12,
            alignment=1,
            textColor=trend_color
        )))
        story.append(Spacer(1, 0.5*cm))
        
        # 对比摘要
        story.append(Paragraph("对比摘要", self.styles['CustomHeading']))
        summary = result['comparison'].get('summary', '无摘要信息')
        story.append(Paragraph(summary, self.styles['CustomBody']))
        story.append(Spacer(1, 0.5*cm))
        
        # 风险变化
        story.append(Paragraph("风险变化分析", self.styles['CustomHeading']))
        risk_changes = result['comparison']['risk_changes']
        
        # 新增风险
        if risk_changes['added']:
            story.append(Paragraph("▶ 新增风险", self.styles['CustomSubHeading']))
            for item in risk_changes['added']:
                risk = item['risk']
                text = f"• {risk.get('risk_type_name', risk.get('risk_type', ''))}: {risk.get('description', '')[:60]}..."
                story.append(Paragraph(text, self.styles['ChangeAdded']))
        
        # 消除风险
        if risk_changes['removed']:
            story.append(Paragraph("▶ 消除风险", self.styles['CustomSubHeading']))
            for item in risk_changes['removed']:
                risk = item['risk']
                text = f"• {risk.get('risk_type_name', risk.get('risk_type', ''))}: {risk.get('description', '')[:60]}..."
                story.append(Paragraph(text, self.styles['ChangeRemoved']))
        
        # 风险等级变化
        if risk_changes['changed']:
            story.append(Paragraph("▶ 风险等级变化", self.styles['CustomSubHeading']))
            
            change_data = [['风险类型', '原等级', '新等级', '变化']]
            for item in risk_changes['changed']:
                old_level = item['old_level']
                new_level = item['new_level']
                change_type = '↑ 上升' if new_level > old_level else '↓ 下降'
                change_data.append([
                    item.get('risk_type', ''),
                    '★' * old_level + '☆' * (5 - old_level),
                    '★' * new_level + '☆' * (5 - new_level),
                    change_type
                ])
            
            change_table = Table(change_data, colWidths=[5*cm, 3.5*cm, 3.5*cm, 3*cm])
            change_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f39c12')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dddddd')),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(change_table)
        
        if not risk_changes['added'] and not risk_changes['removed'] and not risk_changes['changed']:
            story.append(Paragraph("风险项无变化", self.styles['CustomBody']))
        
        story.append(Spacer(1, 0.5*cm))
        
        # 条款变化
        story.append(Paragraph("条款变化分析", self.styles['CustomHeading']))
        clause_changes = result['comparison']['clause_changes']
        
        # 新增条款
        if clause_changes['added']:
            story.append(Paragraph("▶ 新增条款", self.styles['CustomSubHeading']))
            for item in clause_changes['added']:
                clause = item['clause']
                text = f"• {clause.get('clause_type_name', clause.get('clause_type', ''))}"
                story.append(Paragraph(text, self.styles['ChangeAdded']))
        
        # 删除条款
        if clause_changes['removed']:
            story.append(Paragraph("▶ 删除条款", self.styles['CustomSubHeading']))
            for item in clause_changes['removed']:
                clause = item['clause']
                text = f"• {clause.get('clause_type_name', clause.get('clause_type', ''))}"
                story.append(Paragraph(text, self.styles['ChangeRemoved']))
        
        # 修改条款
        if clause_changes['modified']:
            story.append(Paragraph("▶ 修改条款", self.styles['CustomSubHeading']))
            
            mod_data = [['条款类型', '相似度', '变化程度']]
            for item in clause_changes['modified']:
                similarity = item.get('similarity', 0)
                if similarity < 0.5:
                    change_degree = '大幅修改'
                elif similarity < 0.7:
                    change_degree = '中等修改'
                else:
                    change_degree = '小幅修改'
                mod_data.append([
                    item.get('clause_type', ''),
                    f"{similarity:.1%}",
                    change_degree
                ])
            
            mod_table = Table(mod_data, colWidths=[6*cm, 4*cm, 5*cm])
            mod_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dddddd')),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(mod_table)
        
        if not clause_changes['added'] and not clause_changes['removed'] and not clause_changes['modified']:
            story.append(Paragraph("条款无变化", self.styles['CustomBody']))
        
        story.append(Spacer(1, 0.5*cm))
        
        # NLI判断变化
        story.append(Paragraph("NLI判断变化", self.styles['CustomHeading']))
        nli_changes = result['comparison']['nli_changes']
        
        if nli_changes['changed']:
            nli_data = [['假设ID', '假设内容', '原判断', '新判断']]
            for item in nli_changes['changed']:
                hypothesis = item.get('hypothesis', '')
                if len(hypothesis) > 40:
                    hypothesis = hypothesis[:40] + '...'
                nli_data.append([
                    item.get('hypothesis_id', ''),
                    hypothesis,
                    item.get('old_prediction', ''),
                    item.get('new_prediction', '')
                ])
            
            nli_table = Table(nli_data, colWidths=[2*cm, 7*cm, 3*cm, 3*cm])
            nli_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), CHINESE_FONT),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#9b59b6')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('ALIGN', (1, 1), (1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dddddd')),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(nli_table)
        else:
            story.append(Paragraph("NLI判断结果无变化", self.styles['CustomBody']))
        
        story.append(Spacer(1, 0.5*cm))
        
        # 分页 - 详细结果
        story.append(PageBreak())
        
        # 版本1详细结果
        story.append(Paragraph("附录A: 版本1详细审查结果", self.styles['CustomHeading']))
        story.append(Paragraph(f"文档: {v1_name}", self.styles['CustomBody']))
        story.append(Paragraph(f"评分: {score1:.0f}/100", self.styles['CustomBody']))
        
        v1_summary = result['version1']['result'].get('summary', '无摘要')
        story.append(Paragraph(f"摘要: {v1_summary}", self.styles['CustomBody']))
        story.append(Spacer(1, 0.5*cm))
        
        # 版本2详细结果
        story.append(Paragraph("附录B: 版本2详细审查结果", self.styles['CustomHeading']))
        story.append(Paragraph(f"文档: {v2_name}", self.styles['CustomBody']))
        story.append(Paragraph(f"评分: {score2:.0f}/100", self.styles['CustomBody']))
        
        v2_summary = result['version2']['result'].get('summary', '无摘要')
        story.append(Paragraph(f"摘要: {v2_summary}", self.styles['CustomBody']))
        
        # 页脚
        story.append(Spacer(1, 1*cm))
        story.append(Paragraph(
            "—— 本报告由智能合同审查系统自动生成 ——",
            ParagraphStyle(
                name='Footer',
                fontName=CHINESE_FONT,
                fontSize=8,
                alignment=1,
                textColor=colors.HexColor('#999999')
            )
        ))
        
        doc.build(story)


class MainWindow(QMainWindow):
    """主窗口"""
    
    def __init__(self):
        super().__init__()
        self.reviewer: Optional[ContractReviewer] = None
        self.current_result: Optional[dict] = None
        self.pdf_generator = PDFReportGenerator()
        self.current_mode = 'single'
        self.current_file = None
        self.compare_file1 = None
        self.compare_file2 = None
        self.init_ui()
    
    def init_ui(self):
        """初始化界面"""
        self.setWindowTitle("智能合同审查系统")
        self.setMinimumSize(1200, 800)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # 控制面板
        control_group = QGroupBox("控制面板")
        control_layout = QHBoxLayout(control_group)
        
        control_layout.addWidget(QLabel("模型路径:"))
        self.model_path_label = QLabel("未加载")
        self.model_path_label.setStyleSheet("color: gray;")
        control_layout.addWidget(self.model_path_label)
        
        self.load_model_btn = QPushButton("加载模型")
        self.load_model_btn.clicked.connect(self.load_model)
        control_layout.addWidget(self.load_model_btn)
        
        control_layout.addStretch()
        
        control_layout.addWidget(QLabel("假设语言:"))
        self.language_combo = QComboBox()
        self.language_combo.addItems(["English", "中文"])
        control_layout.addWidget(self.language_combo)
        
        main_layout.addWidget(control_group)
        
        # 模式选择
        mode_group = QGroupBox("审查模式")
        mode_layout = QHBoxLayout(mode_group)
        
        self.mode_button_group = QButtonGroup(self)
        
        self.single_mode_radio = QRadioButton("单文档审查")
        self.single_mode_radio.setChecked(True)
        self.single_mode_radio.toggled.connect(self.on_mode_changed)
        self.mode_button_group.addButton(self.single_mode_radio)
        mode_layout.addWidget(self.single_mode_radio)
        
        self.compare_mode_radio = QRadioButton("双文档对比")
        self.compare_mode_radio.toggled.connect(self.on_mode_changed)
        self.mode_button_group.addButton(self.compare_mode_radio)
        mode_layout.addWidget(self.compare_mode_radio)
        
        mode_layout.addStretch()
        
        main_layout.addWidget(mode_group)
        
        # 文件操作区域 - 使用堆叠布局
        self.file_stack_widget = QWidget()
        self.file_stack_layout = QVBoxLayout(self.file_stack_widget)
        self.file_stack_layout.setContentsMargins(0, 0, 0, 0)
        
        # 单文档模式面板
        self.single_file_group = QGroupBox("文件操作 - 单文档模式")
        single_file_layout = QHBoxLayout(self.single_file_group)
        
        self.select_file_btn = QPushButton("选择合同文件")
        self.select_file_btn.clicked.connect(self.select_file)
        self.select_file_btn.setEnabled(False)
        single_file_layout.addWidget(self.select_file_btn)
        
        self.file_label = QLabel("未选择文件")
        self.file_label.setStyleSheet("color: gray;")
        single_file_layout.addWidget(self.file_label)
        
        single_file_layout.addStretch()
        
        self.review_btn = QPushButton("开始审查")
        self.review_btn.clicked.connect(self.start_review)
        self.review_btn.setEnabled(False)
        self.review_btn.setStyleSheet("""
            QPushButton {
                background-color: #667eea;
                color: white;
                padding: 8px 20px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #764ba2; }
            QPushButton:disabled { background-color: #cccccc; }
        """)
        single_file_layout.addWidget(self.review_btn)
        
        self.export_btn = QPushButton("导出PDF报告")
        self.export_btn.clicked.connect(self.export_report)
        self.export_btn.setEnabled(False)
        self.export_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                padding: 8px 20px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #c0392b; }
            QPushButton:disabled { background-color: #cccccc; }
        """)
        single_file_layout.addWidget(self.export_btn)
        
        self.file_stack_layout.addWidget(self.single_file_group)
        
        # 双文档对比模式面板
        self.compare_file_group = QGroupBox("文件操作 - 双文档对比模式")
        compare_file_layout = QVBoxLayout(self.compare_file_group)
        
        # 版本1选择
        v1_layout = QHBoxLayout()
        v1_layout.addWidget(QLabel("版本1:"))
        
        self.select_file1_btn = QPushButton("选择文件")
        self.select_file1_btn.clicked.connect(self.select_compare_file1)
        self.select_file1_btn.setEnabled(False)
        v1_layout.addWidget(self.select_file1_btn)
        
        self.file1_label = QLabel("未选择文件")
        self.file1_label.setStyleSheet("color: gray;")
        v1_layout.addWidget(self.file1_label)
        v1_layout.addStretch()
        compare_file_layout.addLayout(v1_layout)
        
        # 版本2选择
        v2_layout = QHBoxLayout()
        v2_layout.addWidget(QLabel("版本2:"))
        
        self.select_file2_btn = QPushButton("选择文件")
        self.select_file2_btn.clicked.connect(self.select_compare_file2)
        self.select_file2_btn.setEnabled(False)
        v2_layout.addWidget(self.select_file2_btn)
        
        self.file2_label = QLabel("未选择文件")
        self.file2_label.setStyleSheet("color: gray;")
        v2_layout.addWidget(self.file2_label)
        v2_layout.addStretch()
        compare_file_layout.addLayout(v2_layout)
        
        # 对比操作按钮
        compare_btn_layout = QHBoxLayout()
        compare_btn_layout.addStretch()
        
        self.compare_btn = QPushButton("开始对比分析")
        self.compare_btn.clicked.connect(self.start_compare)
        self.compare_btn.setEnabled(False)
        self.compare_btn.setStyleSheet("""
            QPushButton {
                background-color: #9b59b6;
                color: white;
                padding: 8px 20px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #8e44ad; }
            QPushButton:disabled { background-color: #cccccc; }
        """)
        compare_btn_layout.addWidget(self.compare_btn)
        
        self.export_compare_btn = QPushButton("导出对比报告")
        self.export_compare_btn.clicked.connect(self.export_compare_report)
        self.export_compare_btn.setEnabled(False)
        self.export_compare_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                padding: 8px 20px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #c0392b; }
            QPushButton:disabled { background-color: #cccccc; }
        """)
        compare_btn_layout.addWidget(self.export_compare_btn)
        
        compare_file_layout.addLayout(compare_btn_layout)
        
        self.compare_file_group.setVisible(False)
        self.file_stack_layout.addWidget(self.compare_file_group)
        
        main_layout.addWidget(self.file_stack_widget)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)
        
        # 结果标签页
        self.tabs = QTabWidget()
        
        # 单文档结果标签页
        self._setup_single_result_tabs()
        
        # 对比结果标签页（初始隐藏）
        self._setup_compare_result_tabs()
        
        main_layout.addWidget(self.tabs)
        
        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪 - 请先加载模型")
    
    def _setup_single_result_tabs(self):
        """设置单文档结果标签页"""
        # 概览
        self.overview_tab = QWidget()
        overview_layout = QVBoxLayout(self.overview_tab)
        
        score_layout = QHBoxLayout()
        self.score_label = QLabel("--")
        self.score_label.setFont(QFont("Arial", 48, QFont.Bold))
        self.score_label.setAlignment(Qt.AlignCenter)
        score_layout.addWidget(self.score_label)
        
        self.score_desc = QLabel("等待审查")
        self.score_desc.setAlignment(Qt.AlignCenter)
        score_layout.addWidget(self.score_desc)
        overview_layout.addLayout(score_layout)
        
        overview_layout.addWidget(QLabel("审查摘要:"))
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setMaximumHeight(150)
        overview_layout.addWidget(self.summary_text)
        
        overview_layout.addWidget(QLabel("改进建议:"))
        self.recommendations_text = QTextEdit()
        self.recommendations_text.setReadOnly(True)
        overview_layout.addWidget(self.recommendations_text)
        
        self.tabs.addTab(self.overview_tab, "概览")
        
        # NLI分析
        self.nli_tab = QWidget()
        nli_layout = QVBoxLayout(self.nli_tab)
        self.nli_table = QTableWidget()
        self.nli_table.setColumnCount(4)
        self.nli_table.setHorizontalHeaderLabels(["假设ID", "假设内容", "结果", "置信度"])
        self.nli_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        nli_layout.addWidget(self.nli_table)
        self.tabs.addTab(self.nli_tab, "NLI分析")
        
        # 风险检测
        self.risk_tab = QWidget()
        risk_layout = QVBoxLayout(self.risk_tab)
        self.risk_table = QTableWidget()
        self.risk_table.setColumnCount(5)
        self.risk_table.setHorizontalHeaderLabels(["风险类型", "风险等级", "描述", "相关条款", "建议"])
        self.risk_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.risk_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        risk_layout.addWidget(self.risk_table)
        self.tabs.addTab(self.risk_tab, "风险检测")
        
        # 条款分析
        self.clause_tab = QWidget()
        clause_layout = QVBoxLayout(self.clause_tab)
        self.clause_table = QTableWidget()
        self.clause_table.setColumnCount(4)
        self.clause_table.setHorizontalHeaderLabels(["条款类型", "条款内容", "完整性", "置信度"])
        self.clause_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        clause_layout.addWidget(self.clause_table)
        self.tabs.addTab(self.clause_tab, "条款分析")
        
        # 原始JSON
        self.json_tab = QWidget()
        json_layout = QVBoxLayout(self.json_tab)
        self.json_text = QTextEdit()
        self.json_text.setReadOnly(True)
        self.json_text.setFont(QFont("Consolas", 10))
        json_layout.addWidget(self.json_text)
        self.tabs.addTab(self.json_tab, "原始数据")
    
    def _setup_compare_result_tabs(self):
        """设置对比结果标签页"""
        # 对比概览
        self.compare_overview_tab = QWidget()
        compare_overview_layout = QVBoxLayout(self.compare_overview_tab)
        
        # 评分对比区域
        score_compare_group = QGroupBox("评分对比")
        score_compare_layout = QHBoxLayout(score_compare_group)
        
        # 版本1评分
        v1_score_layout = QVBoxLayout()
        v1_score_layout.addWidget(QLabel("版本1"))
        self.v1_score_label = QLabel("--")
        self.v1_score_label.setFont(QFont("Arial", 36, QFont.Bold))
        self.v1_score_label.setAlignment(Qt.AlignCenter)
        v1_score_layout.addWidget(self.v1_score_label)
        self.v1_score_desc = QLabel("")
        self.v1_score_desc.setAlignment(Qt.AlignCenter)
        v1_score_layout.addWidget(self.v1_score_desc)
        score_compare_layout.addLayout(v1_score_layout)
        
        # 变化箭头
        change_layout = QVBoxLayout()
        self.score_change_label = QLabel("→")
        self.score_change_label.setFont(QFont("Arial", 24))
        self.score_change_label.setAlignment(Qt.AlignCenter)
        change_layout.addWidget(self.score_change_label)
        self.score_change_value = QLabel("")
        self.score_change_value.setAlignment(Qt.AlignCenter)
        change_layout.addWidget(self.score_change_value)
        score_compare_layout.addLayout(change_layout)
        
        # 版本2评分
        v2_score_layout = QVBoxLayout()
        v2_score_layout.addWidget(QLabel("版本2"))
        self.v2_score_label = QLabel("--")
        self.v2_score_label.setFont(QFont("Arial", 36, QFont.Bold))
        self.v2_score_label.setAlignment(Qt.AlignCenter)
        v2_score_layout.addWidget(self.v2_score_label)
        self.v2_score_desc = QLabel("")
        self.v2_score_desc.setAlignment(Qt.AlignCenter)
        v2_score_layout.addWidget(self.v2_score_desc)
        score_compare_layout.addLayout(v2_score_layout)
        
        compare_overview_layout.addWidget(score_compare_group)
        
        # 对比摘要
        compare_overview_layout.addWidget(QLabel("对比摘要:"))
        self.compare_summary_text = QTextEdit()
        self.compare_summary_text.setReadOnly(True)
        self.compare_summary_text.setMaximumHeight(150)
        compare_overview_layout.addWidget(self.compare_summary_text)
        
        # 变化统计
        stats_group = QGroupBox("变化统计")
        stats_layout = QGridLayout(stats_group)
        
        stats_layout.addWidget(QLabel("风险新增:"), 0, 0)
        self.risk_added_label = QLabel("0")
        self.risk_added_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
        stats_layout.addWidget(self.risk_added_label, 0, 1)
        
        stats_layout.addWidget(QLabel("风险消除:"), 0, 2)
        self.risk_removed_label = QLabel("0")
        self.risk_removed_label.setStyleSheet("color: #27ae60; font-weight: bold;")
        stats_layout.addWidget(self.risk_removed_label, 0, 3)
        
        stats_layout.addWidget(QLabel("风险等级变化:"), 0, 4)
        self.risk_changed_label = QLabel("0")
        self.risk_changed_label.setStyleSheet("color: #f39c12; font-weight: bold;")
        stats_layout.addWidget(self.risk_changed_label, 0, 5)
        
        stats_layout.addWidget(QLabel("条款新增:"), 1, 0)
        self.clause_added_label = QLabel("0")
        self.clause_added_label.setStyleSheet("color: #27ae60; font-weight: bold;")
        stats_layout.addWidget(self.clause_added_label, 1, 1)
        
        stats_layout.addWidget(QLabel("条款删除:"), 1, 2)
        self.clause_removed_label = QLabel("0")
        self.clause_removed_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
        stats_layout.addWidget(self.clause_removed_label, 1, 3)
        
        stats_layout.addWidget(QLabel("条款修改:"), 1, 4)
        self.clause_modified_label = QLabel("0")
        self.clause_modified_label.setStyleSheet("color: #3498db; font-weight: bold;")
        stats_layout.addWidget(self.clause_modified_label, 1, 5)
        
        stats_layout.addWidget(QLabel("NLI判断变化:"), 2, 0)
        self.nli_changed_label = QLabel("0")
        self.nli_changed_label.setStyleSheet("color: #9b59b6; font-weight: bold;")
        stats_layout.addWidget(self.nli_changed_label, 2, 1)
        
        compare_overview_layout.addWidget(stats_group)
        
        self.tabs.addTab(self.compare_overview_tab, "对比概览")
        
        # 风险变化标签页
        self.risk_change_tab = QWidget()
        risk_change_layout = QVBoxLayout(self.risk_change_tab)
        
        self.risk_change_table = QTableWidget()
        self.risk_change_table.setColumnCount(5)
        self.risk_change_table.setHorizontalHeaderLabels(["变化类型", "风险类型", "原等级", "新等级", "描述"])
        self.risk_change_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        risk_change_layout.addWidget(self.risk_change_table)
        
        self.tabs.addTab(self.risk_change_tab, "风险变化")
        
        # 条款变化标签页
        self.clause_change_tab = QWidget()
        clause_change_layout = QVBoxLayout(self.clause_change_tab)
        
        self.clause_change_table = QTableWidget()
        self.clause_change_table.setColumnCount(4)
        self.clause_change_table.setHorizontalHeaderLabels(["变化类型", "条款类型", "相似度", "说明"])
        self.clause_change_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        clause_change_layout.addWidget(self.clause_change_table)
        
        self.tabs.addTab(self.clause_change_tab, "条款变化")
        
        # NLI变化标签页
        self.nli_change_tab = QWidget()
        nli_change_layout = QVBoxLayout(self.nli_change_tab)
        
        self.nli_change_table = QTableWidget()
        self.nli_change_table.setColumnCount(5)
        self.nli_change_table.setHorizontalHeaderLabels(["假设ID", "假设内容", "原判断", "新判断", "置信度变化"])
        self.nli_change_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        nli_change_layout.addWidget(self.nli_change_table)
        
        self.tabs.addTab(self.nli_change_tab, "NLI变化")
        
        # 并排对比标签页
        self.side_by_side_tab = QWidget()
        side_by_side_layout = QHBoxLayout(self.side_by_side_tab)
        
        # 版本1详情
        v1_group = QGroupBox("版本1详情")
        v1_layout = QVBoxLayout(v1_group)
        self.v1_detail_text = QTextEdit()
        self.v1_detail_text.setReadOnly(True)
        v1_layout.addWidget(self.v1_detail_text)
        side_by_side_layout.addWidget(v1_group)
        
        # 版本2详情
        v2_group = QGroupBox("版本2详情")
        v2_layout = QVBoxLayout(v2_group)
        self.v2_detail_text = QTextEdit()
        self.v2_detail_text.setReadOnly(True)
        v2_layout.addWidget(self.v2_detail_text)
        side_by_side_layout.addWidget(v2_group)
        
        self.tabs.addTab(self.side_by_side_tab, "并排对比")
        
        # 对比原始JSON
        self.compare_json_tab = QWidget()
        compare_json_layout = QVBoxLayout(self.compare_json_tab)
        self.compare_json_text = QTextEdit()
        self.compare_json_text.setReadOnly(True)
        self.compare_json_text.setFont(QFont("Consolas", 10))
        compare_json_layout.addWidget(self.compare_json_text)
        self.tabs.addTab(self.compare_json_tab, "对比原始数据")
        
        # 初始隐藏对比相关标签页
        self._hide_compare_tabs()
    
    def _hide_compare_tabs(self):
        """隐藏对比相关标签页"""
        compare_tabs = [
            self.compare_overview_tab,
            self.risk_change_tab,
            self.clause_change_tab,
            self.nli_change_tab,
            self.side_by_side_tab,
            self.compare_json_tab
        ]
        for tab in compare_tabs:
            index = self.tabs.indexOf(tab)
            if index >= 0:
                self.tabs.removeTab(index)
    
    def _show_compare_tabs(self):
        """显示对比相关标签页"""
        # 先移除所有标签页
        while self.tabs.count() > 0:
            self.tabs.removeTab(0)
        
        # 添加对比相关标签页
        self.tabs.addTab(self.compare_overview_tab, "对比概览")
        self.tabs.addTab(self.risk_change_tab, "风险变化")
        self.tabs.addTab(self.clause_change_tab, "条款变化")
        self.tabs.addTab(self.nli_change_tab, "NLI变化")
        self.tabs.addTab(self.side_by_side_tab, "并排对比")
        self.tabs.addTab(self.compare_json_tab, "对比原始数据")
    
    def _show_single_tabs(self):
        """显示单文档相关标签页"""
        # 先移除所有标签页
        while self.tabs.count() > 0:
            self.tabs.removeTab(0)
        
        # 添加单文档相关标签页
        self.tabs.addTab(self.overview_tab, "概览")
        self.tabs.addTab(self.nli_tab, "NLI分析")
        self.tabs.addTab(self.risk_tab, "风险检测")
        self.tabs.addTab(self.clause_tab, "条款分析")
        self.tabs.addTab(self.json_tab, "原始数据")
    
    def on_mode_changed(self):
        """模式切换"""
        if self.single_mode_radio.isChecked():
            self.current_mode = 'single'
            self.single_file_group.setVisible(True)
            self.compare_file_group.setVisible(False)
            self._show_single_tabs()
            self.status_bar.showMessage("已切换到单文档审查模式")
        else:
            self.current_mode = 'compare'
            self.single_file_group.setVisible(False)
            self.compare_file_group.setVisible(True)
            self._show_compare_tabs()
            self.status_bar.showMessage("已切换到双文档对比模式")
        
        # 重置结果
        self.current_result = None
        self.export_btn.setEnabled(False)
        self.export_compare_btn.setEnabled(False)
    
    def load_model(self):
        """加载模型"""
        model_dir = QFileDialog.getExistingDirectory(self, "选择模型目录", "", QFileDialog.ShowDirsOnly)
        
        if not model_dir:
            return
        
        try:
            self.status_bar.showMessage("正在加载模型...")
            QApplication.processEvents()
            
            self.reviewer = ContractReviewer(
                model_path=model_dir,
                model_type='nli',
                device='auto',
                use_cache=True
            )
            
            self.model_path_label.setText(model_dir)
            self.model_path_label.setStyleSheet("color: green;")
            
            # 启用文件选择按钮
            self.select_file_btn.setEnabled(True)
            self.select_file1_btn.setEnabled(True)
            self.select_file2_btn.setEnabled(True)
            
            self.status_bar.showMessage("模型加载成功")
            QMessageBox.information(self, "成功", "模型加载成功！")
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"模型加载失败:\n{str(e)}")
            self.status_bar.showMessage("模型加载失败")
    
    def select_file(self):
        """选择单文档文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择合同文件", "",
            "支持的文件 (*.pdf *.docx *.doc *.txt);;PDF文件 (*.pdf);;Word文件 (*.docx *.doc);;文本文件 (*.txt)"
        )
        
        if file_path:
            self.current_file = file_path
            self.file_label.setText(Path(file_path).name)
            self.file_label.setStyleSheet("color: black;")
            self.review_btn.setEnabled(True)
            self.status_bar.showMessage(f"已选择: {Path(file_path).name}")
    
    def select_compare_file1(self):
        """选择对比文件1（版本1）"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择版本1合同文件", "",
            "支持的文件 (*.pdf *.docx *.doc *.txt);;PDF文件 (*.pdf);;Word文件 (*.docx *.doc);;文本文件 (*.txt)"
        )
        
        if file_path:
            self.compare_file1 = file_path
            self.file1_label.setText(Path(file_path).name)
            self.file1_label.setStyleSheet("color: black;")
            self._check_compare_ready()
            self.status_bar.showMessage(f"版本1已选择: {Path(file_path).name}")
    
    def select_compare_file2(self):
        """选择对比文件2（版本2）"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择版本2合同文件", "",
            "支持的文件 (*.pdf *.docx *.doc *.txt);;PDF文件 (*.pdf);;Word文件 (*.docx *.doc);;文本文件 (*.txt)"
        )
        
        if file_path:
            self.compare_file2 = file_path
            self.file2_label.setText(Path(file_path).name)
            self.file2_label.setStyleSheet("color: black;")
            self._check_compare_ready()
            self.status_bar.showMessage(f"版本2已选择: {Path(file_path).name}")
    
    def _check_compare_ready(self):
        """检查是否可以开始对比"""
        if self.compare_file1 and self.compare_file2:
            self.compare_btn.setEnabled(True)
        else:
            self.compare_btn.setEnabled(False)
    
    def start_review(self):
        """开始单文档审查"""
        if not self.reviewer or not self.current_file:
            return
        
        hypotheses = NDA_HYPOTHESES
        
        self.review_btn.setEnabled(False)
        self.select_file_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        
        self.review_thread = ReviewThread(self.reviewer, self.current_file, hypotheses)
        self.review_thread.finished.connect(self.on_review_finished)
        self.review_thread.error.connect(self.on_review_error)
        self.review_thread.progress.connect(self.on_review_progress)
        self.review_thread.start()
        
        self.status_bar.showMessage("正在审查合同...")
    
    def start_compare(self):
        """开始双文档对比"""
        if not self.reviewer or not self.compare_file1 or not self.compare_file2:
            return
        
        hypotheses = NDA_HYPOTHESES
        
        self.compare_btn.setEnabled(False)
        self.select_file1_btn.setEnabled(False)
        self.select_file2_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        
        self.compare_thread = CompareThread(
            self.reviewer, 
            self.compare_file1, 
            self.compare_file2, 
            hypotheses
        )
        self.compare_thread.finished.connect(self.on_compare_finished)
        self.compare_thread.error.connect(self.on_compare_error)
        self.compare_thread.progress.connect(self.on_review_progress)
        self.compare_thread.start()
        
        self.status_bar.showMessage("正在进行对比分析...")
    
    def on_review_progress(self, message: str):
        """审查进度更新"""
        self.status_bar.showMessage(message)
    
    def on_review_finished(self, result: dict):
        """单文档审查完成"""
        self.current_result = result
        
        self.review_btn.setEnabled(True)
        self.select_file_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        self.update_results(result)
        self.status_bar.showMessage("审查完成")
    
    def on_review_error(self, error_msg: str):
        """单文档审查出错"""
        self.review_btn.setEnabled(True)
        self.select_file_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        QMessageBox.critical(self, "审查失败", f"审查过程中出错:\n{error_msg}")
        self.status_bar.showMessage("审查失败")
    
    def on_compare_finished(self, result: dict):
        """对比分析完成"""
        self.current_result = result
        
        self.compare_btn.setEnabled(True)
        self.select_file1_btn.setEnabled(True)
        self.select_file2_btn.setEnabled(True)
        self.export_compare_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        self.update_compare_results(result)
        self.status_bar.showMessage("对比分析完成")
    
    def on_compare_error(self, error_msg: str):
        """对比分析出错"""
        self.compare_btn.setEnabled(True)
        self.select_file1_btn.setEnabled(True)
        self.select_file2_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        QMessageBox.critical(self, "对比失败", f"对比分析过程中出错:\n{error_msg}")
        self.status_bar.showMessage("对比分析失败")
    
    def update_results(self, result: dict):
        """更新单文档结果显示"""
        # 更新概览
        score = result.get('overall_score', 0)
        self.score_label.setText(f"{score:.0f}")
        
        if score >= 70:
            self.score_label.setStyleSheet("color: #27ae60;")
            self.score_desc.setText("风险较低")
        elif score >= 40:
            self.score_label.setStyleSheet("color: #f39c12;")
            self.score_desc.setText("存在一定风险")
        else:
            self.score_label.setStyleSheet("color: #e74c3c;")
            self.score_desc.setText("风险较高")
        
        self.summary_text.setText(result.get('summary', '无摘要'))
        
        recommendations = result.get('recommendations', [])
        self.recommendations_text.setText('\n'.join(f"• {r}" for r in recommendations) if recommendations else "无建议")
        
        # 更新NLI分析表
        nli_results = result.get('nli_results', [])
        self.nli_table.setRowCount(len(nli_results))
        
        for i, nli in enumerate(nli_results):
            self.nli_table.setItem(i, 0, QTableWidgetItem(nli.get('hypothesis_id', '')))
            self.nli_table.setItem(i, 1, QTableWidgetItem(nli.get('hypothesis', '')))
            
            prediction = nli.get('prediction', '')
            pred_item = QTableWidgetItem(prediction)
            if prediction == 'Entailment':
                pred_item.setBackground(QColor(39, 174, 96, 50))
            elif prediction == 'Contradiction':
                pred_item.setBackground(QColor(231, 76, 60, 50))
            else:
                pred_item.setBackground(QColor(149, 165, 166, 50))
            self.nli_table.setItem(i, 2, pred_item)
            
            confidence = nli.get('confidence', 0)
            self.nli_table.setItem(i, 3, QTableWidgetItem(f"{confidence:.2%}"))
        
        # 更新风险表
        risk_items = result.get('risk_items', [])
        self.risk_table.setRowCount(len(risk_items))
        
        for i, risk in enumerate(risk_items):
            self.risk_table.setItem(i, 0, QTableWidgetItem(risk.get('risk_type_name', risk.get('risk_type', ''))))
            
            level = risk.get('risk_level', 0)
            level_item = QTableWidgetItem(f"{'★' * level}{'☆' * (5-level)}")
            if level >= 4:
                level_item.setBackground(QColor(231, 76, 60, 50))
            elif level >= 3:
                level_item.setBackground(QColor(243, 156, 18, 50))
            else:
                level_item.setBackground(QColor(39, 174, 96, 50))
            self.risk_table.setItem(i, 1, level_item)
            
            self.risk_table.setItem(i, 2, QTableWidgetItem(risk.get('description', '')))
            clause_text = risk.get('clause_text', '')
            if len(clause_text) > 100:
                clause_text = clause_text[:100] + '...'
            self.risk_table.setItem(i, 3, QTableWidgetItem(clause_text))
            self.risk_table.setItem(i, 4, QTableWidgetItem(risk.get('suggestion', '')))
        
        # 更新条款分析表
        clause_analysis = result.get('clause_analysis', [])
        self.clause_table.setRowCount(len(clause_analysis))
        
        for i, clause in enumerate(clause_analysis):
            self.clause_table.setItem(i, 0, QTableWidgetItem(clause.get('clause_type_name', clause.get('clause_type', ''))))
            self.clause_table.setItem(i, 1, QTableWidgetItem(clause.get('text_preview', '')))
            
            completeness = clause.get('completeness', {})
            is_complete = completeness.get('is_complete', True)
            complete_item = QTableWidgetItem("完整" if is_complete else "不完整")
            complete_item.setBackground(QColor(39, 174, 96, 50) if is_complete else QColor(243, 156, 18, 50))
            self.clause_table.setItem(i, 2, complete_item)
            
            self.clause_table.setItem(i, 3, QTableWidgetItem(f"{clause.get('confidence', 0):.2%}"))
        
        # 更新原始JSON
        self.json_text.setText(json.dumps(result, ensure_ascii=False, indent=2))
    
    def update_compare_results(self, result: dict):
        """更新对比结果显示"""
        v1_result = result['version1']['result']
        v2_result = result['version2']['result']
        comparison = result['comparison']
        
        # 更新评分对比
        score1 = v1_result.get('overall_score', 0)
        score2 = v2_result.get('overall_score', 0)
        score_change = comparison['score_change']
        
        self.v1_score_label.setText(f"{score1:.0f}")
        self.v2_score_label.setText(f"{score2:.0f}")
        
        # 设置评分颜色
        for score, label, desc_label in [
            (score1, self.v1_score_label, self.v1_score_desc),
            (score2, self.v2_score_label, self.v2_score_desc)
        ]:
            if score >= 70:
                label.setStyleSheet("color: #27ae60;")
                desc_label.setText("风险较低")
            elif score >= 40:
                label.setStyleSheet("color: #f39c12;")
                desc_label.setText("存在一定风险")
            else:
                label.setStyleSheet("color: #e74c3c;")
                desc_label.setText("风险较高")
        
        # 设置变化显示
        if score_change > 0:
            self.score_change_label.setText("↑")
            self.score_change_label.setStyleSheet("color: #27ae60; font-size: 24px;")
            self.score_change_value.setText(f"+{score_change:.1f}")
            self.score_change_value.setStyleSheet("color: #27ae60;")
        elif score_change < 0:
            self.score_change_label.setText("↓")
            self.score_change_label.setStyleSheet("color: #e74c3c; font-size: 24px;")
            self.score_change_value.setText(f"{score_change:.1f}")
            self.score_change_value.setStyleSheet("color: #e74c3c;")
        else:
            self.score_change_label.setText("→")
            self.score_change_label.setStyleSheet("color: #666666; font-size: 24px;")
            self.score_change_value.setText("无变化")
            self.score_change_value.setStyleSheet("color: #666666;")
        
        # 更新对比摘要
        self.compare_summary_text.setText(comparison.get('summary', '无摘要'))
        
        # 更新变化统计
        risk_changes = comparison['risk_changes']
        clause_changes = comparison['clause_changes']
        nli_changes = comparison['nli_changes']
        
        self.risk_added_label.setText(str(len(risk_changes['added'])))
        self.risk_removed_label.setText(str(len(risk_changes['removed'])))
        self.risk_changed_label.setText(str(len(risk_changes['changed'])))
        
        self.clause_added_label.setText(str(len(clause_changes['added'])))
        self.clause_removed_label.setText(str(len(clause_changes['removed'])))
        self.clause_modified_label.setText(str(len(clause_changes['modified'])))
        
        self.nli_changed_label.setText(str(nli_changes['total_changed']))
        
        # 更新风险变化表
        self._update_risk_change_table(risk_changes)
        
        # 更新条款变化表
        self._update_clause_change_table(clause_changes)
        
        # 更新NLI变化表
        self._update_nli_change_table(nli_changes)
        
        # 更新并排对比
        self._update_side_by_side(v1_result, v2_result, result['version1']['file_name'], result['version2']['file_name'])
        
        # 更新原始JSON
        self.compare_json_text.setText(json.dumps(result, ensure_ascii=False, indent=2))
    
    def _update_risk_change_table(self, risk_changes: dict):
        """更新风险变化表"""
        rows = []
        
        # 新增风险
        for item in risk_changes['added']:
            risk = item['risk']
            rows.append(('新增', risk.get('risk_type_name', risk.get('risk_type', '')), 
                        '-', f"{'★' * risk.get('risk_level', 0)}{'☆' * (5 - risk.get('risk_level', 0))}", 
                        risk.get('description', '')))
        
        # 消除风险
        for item in risk_changes['removed']:
            risk = item['risk']
            rows.append(('消除', risk.get('risk_type_name', risk.get('risk_type', '')), 
                        f"{'★' * risk.get('risk_level', 0)}{'☆' * (5 - risk.get('risk_level', 0))}", '-', 
                        risk.get('description', '')))
        
        # 等级变化
        for item in risk_changes['changed']:
            old_level = item['old_level']
            new_level = item['new_level']
            change_type = '等级上升' if new_level > old_level else '等级下降'
            rows.append((change_type, item.get('risk_type', ''), 
                        f"{'★' * old_level}{'☆' * (5 - old_level)}", 
                        f"{'★' * new_level}{'☆' * (5 - new_level)}", 
                        item.get('new_risk', {}).get('description', '')))
        
        self.risk_change_table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            change_type, risk_type, old_level, new_level, desc = row
            
            # 变化类型
            type_item = QTableWidgetItem(change_type)
            if change_type == '新增':
                type_item.setBackground(QColor(231, 76, 60, 50))
            elif change_type == '消除':
                type_item.setBackground(QColor(39, 174, 96, 50))
            else:
                type_item.setBackground(QColor(243, 156, 18, 50))
            self.risk_change_table.setItem(i, 0, type_item)
            
            self.risk_change_table.setItem(i, 1, QTableWidgetItem(risk_type))
            self.risk_change_table.setItem(i, 2, QTableWidgetItem(old_level))
            self.risk_change_table.setItem(i, 3, QTableWidgetItem(new_level))
            self.risk_change_table.setItem(i, 4, QTableWidgetItem(desc))
    
    def _update_clause_change_table(self, clause_changes: dict):
        """更新条款变化表"""
        rows = []
        
        # 新增条款
        for item in clause_changes['added']:
            clause = item['clause']
            rows.append(('新增', clause.get('clause_type_name', clause.get('clause_type', '')), 
                        '-', '新增条款'))
        
        # 删除条款
        for item in clause_changes['removed']:
            clause = item['clause']
            rows.append(('删除', clause.get('clause_type_name', clause.get('clause_type', '')), 
                        '-', '删除条款'))
        
        # 修改条款
        for item in clause_changes['modified']:
            similarity = item.get('similarity', 0)
            if similarity < 0.5:
                change_desc = '大幅修改'
            elif similarity < 0.7:
                change_desc = '中等修改'
            else:
                change_desc = '小幅修改'
            rows.append(('修改', item.get('clause_type', ''), 
                        f"{similarity:.1%}", change_desc))
        
        self.clause_change_table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            change_type, clause_type, similarity, desc = row
            
            # 变化类型
            type_item = QTableWidgetItem(change_type)
            if change_type == '新增':
                type_item.setBackground(QColor(39, 174, 96, 50))
            elif change_type == '删除':
                type_item.setBackground(QColor(231, 76, 60, 50))
            else:
                type_item.setBackground(QColor(52, 152, 219, 50))
            self.clause_change_table.setItem(i, 0, type_item)
            
            self.clause_change_table.setItem(i, 1, QTableWidgetItem(clause_type))
            self.clause_change_table.setItem(i, 2, QTableWidgetItem(similarity))
            self.clause_change_table.setItem(i, 3, QTableWidgetItem(desc))
    
    def _update_nli_change_table(self, nli_changes: dict):
        """更新NLI变化表"""
        changed = nli_changes.get('changed', [])
        
        self.nli_change_table.setRowCount(len(changed))
        for i, item in enumerate(changed):
            self.nli_change_table.setItem(i, 0, QTableWidgetItem(item.get('hypothesis_id', '')))
            
            hypothesis = item.get('hypothesis', '')
            if len(hypothesis) > 60:
                hypothesis = hypothesis[:60] + '...'
            self.nli_change_table.setItem(i, 1, QTableWidgetItem(hypothesis))
            
            # 原判断
            old_pred = item.get('old_prediction', '')
            old_item = QTableWidgetItem(old_pred)
            if old_pred == 'Entailment':
                old_item.setBackground(QColor(39, 174, 96, 50))
            elif old_pred == 'Contradiction':
                old_item.setBackground(QColor(231, 76, 60, 50))
            else:
                old_item.setBackground(QColor(149, 165, 166, 50))
            self.nli_change_table.setItem(i, 2, old_item)
            
            # 新判断
            new_pred = item.get('new_prediction', '')
            new_item = QTableWidgetItem(new_pred)
            if new_pred == 'Entailment':
                new_item.setBackground(QColor(39, 174, 96, 50))
            elif new_pred == 'Contradiction':
                new_item.setBackground(QColor(231, 76, 60, 50))
            else:
                new_item.setBackground(QColor(149, 165, 166, 50))
            self.nli_change_table.setItem(i, 3, new_item)
            
            # 置信度变化
            old_conf = item.get('old_confidence', 0)
            new_conf = item.get('new_confidence', 0)
            conf_change = new_conf - old_conf
            conf_text = f"{old_conf:.1%} → {new_conf:.1%} ({'+' if conf_change >= 0 else ''}{conf_change:.1%})"
            self.nli_change_table.setItem(i, 4, QTableWidgetItem(conf_text))
    
    def _update_side_by_side(self, v1_result: dict, v2_result: dict, v1_name: str, v2_name: str):
        """更新并排对比视图"""
        # 版本1详情
        v1_text = f"文档: {v1_name}\n"
        v1_text += f"评分: {v1_result.get('overall_score', 0):.0f}/100\n\n"
        v1_text += f"摘要:\n{v1_result.get('summary', '无摘要')}\n\n"
        
        v1_text += "风险项:\n"
        for risk in v1_result.get('risk_items', []):
            level = risk.get('risk_level', 0)
            v1_text += f"  • {risk.get('risk_type_name', risk.get('risk_type', ''))}: "
            v1_text += f"{'★' * level}{'☆' * (5-level)}\n"
            v1_text += f"    {risk.get('description', '')[:80]}...\n"
        
        v1_text += "\n条款:\n"
        for clause in v1_result.get('clause_analysis', []):
            completeness = clause.get('completeness', {})
            is_complete = completeness.get('is_complete', True)
            v1_text += f"  • {clause.get('clause_type_name', clause.get('clause_type', ''))}: "
            v1_text += f"{'完整' if is_complete else '不完整'}\n"
        
        v1_text += "\n改进建议:\n"
        for i, rec in enumerate(v1_result.get('recommendations', []), 1):
            v1_text += f"  {i}. {rec}\n"
        
        self.v1_detail_text.setText(v1_text)
        
        # 版本2详情
        v2_text = f"文档: {v2_name}\n"
        v2_text += f"评分: {v2_result.get('overall_score', 0):.0f}/100\n\n"
        v2_text += f"摘要:\n{v2_result.get('summary', '无摘要')}\n\n"
        
        v2_text += "风险项:\n"
        for risk in v2_result.get('risk_items', []):
            level = risk.get('risk_level', 0)
            v2_text += f"  • {risk.get('risk_type_name', risk.get('risk_type', ''))}: "
            v2_text += f"{'★' * level}{'☆' * (5-level)}\n"
            v2_text += f"    {risk.get('description', '')[:80]}...\n"
        
        v2_text += "\n条款:\n"
        for clause in v2_result.get('clause_analysis', []):
            completeness = clause.get('completeness', {})
            is_complete = completeness.get('is_complete', True)
            v2_text += f"  • {clause.get('clause_type_name', clause.get('clause_type', ''))}: "
            v2_text += f"{'完整' if is_complete else '不完整'}\n"
        
        v2_text += "\n改进建议:\n"
        for i, rec in enumerate(v2_result.get('recommendations', []), 1):
            v2_text += f"  {i}. {rec}\n"
        
        self.v2_detail_text.setText(v2_text)
    
    def export_report(self):
        """导出单文档PDF报告"""
        if not self.current_result:
            return
        
        default_name = f"合同审查报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出PDF报告", default_name,
            "PDF文件 (*.pdf)"
        )
        
        if not file_path:
            return
        
        if not file_path.lower().endswith('.pdf'):
            file_path += '.pdf'
        
        try:
            self.status_bar.showMessage("正在生成PDF报告...")
            QApplication.processEvents()
            
            self.pdf_generator.generate(self.current_result, file_path)
            
            QMessageBox.information(self, "成功", f"PDF报告已导出到:\n{file_path}")
            self.status_bar.showMessage(f"报告已导出: {file_path}")
            
            self._open_file_dialog(file_path)
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出PDF失败:\n{str(e)}")
            self.status_bar.showMessage("导出失败")
    
    def export_compare_report(self):
        """导出对比PDF报告"""
        if not self.current_result or self.current_result.get('mode') != 'compare':
            return
        
        default_name = f"合同对比报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出对比PDF报告", default_name,
            "PDF文件 (*.pdf)"
        )
        
        if not file_path:
            return
        
        if not file_path.lower().endswith('.pdf'):
            file_path += '.pdf'
        
        try:
            self.status_bar.showMessage("正在生成对比PDF报告...")
            QApplication.processEvents()
            
            self.pdf_generator.generate_compare_report(self.current_result, file_path)
            
            QMessageBox.information(self, "成功", f"对比PDF报告已导出到:\n{file_path}")
            self.status_bar.showMessage(f"对比报告已导出: {file_path}")
            
            self._open_file_dialog(file_path)
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出对比PDF失败:\n{str(e)}")
            self.status_bar.showMessage("导出失败")
    
    def _open_file_dialog(self, file_path: str):
        """询问是否打开文件"""
        reply = QMessageBox.question(
            self, "打开文件",
            "是否立即打开PDF报告？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        )
        
        if reply == QMessageBox.Yes:
            import subprocess
            import platform
            
            if platform.system() == 'Windows':
                os.startfile(file_path)
            elif platform.system() == 'Darwin':
                subprocess.call(['open', file_path])
            else:
                subprocess.call(['xdg-open', file_path])


def main():
    """主函数"""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # 设置应用样式
    app.setStyleSheet("""
        QMainWindow {
            background-color: #f5f6fa;
        }
        QGroupBox {
            font-weight: bold;
            border: 1px solid #dcdde1;
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 10px;
            background-color: white;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
            color: #2f3640;
        }
        QTableWidget {
            border: 1px solid #dcdde1;
            border-radius: 5px;
            background-color: white;
            gridline-color: #f1f2f6;
        }
        QTableWidget::item {
            padding: 5px;
        }
        QHeaderView::section {
            background-color: #667eea;
            color: white;
            padding: 8px;
            border: none;
            font-weight: bold;
        }
        QTextEdit {
            border: 1px solid #dcdde1;
            border-radius: 5px;
            background-color: white;
            padding: 5px;
        }
        QTabWidget::pane {
            border: 1px solid #dcdde1;
            border-radius: 5px;
            background-color: white;
        }
        QTabBar::tab {
            background-color: #f1f2f6;
            padding: 8px 16px;
            margin-right: 2px;
            border-top-left-radius: 5px;
            border-top-right-radius: 5px;
        }
        QTabBar::tab:selected {
            background-color: #667eea;
            color: white;
        }
        QTabBar::tab:hover:!selected {
            background-color: #dcdde1;
        }
        QProgressBar {
            border: 1px solid #dcdde1;
            border-radius: 5px;
            text-align: center;
            background-color: #f1f2f6;
        }
        QProgressBar::chunk {
            background-color: #667eea;
            border-radius: 5px;
        }
        QRadioButton {
            spacing: 8px;
            font-size: 13px;
        }
        QRadioButton::indicator {
            width: 18px;
            height: 18px;
        }
        QRadioButton::indicator:checked {
            background-color: #667eea;
            border: 2px solid #667eea;
            border-radius: 9px;
        }
        QRadioButton::indicator:unchecked {
            background-color: white;
            border: 2px solid #dcdde1;
            border-radius: 9px;
        }
        QComboBox {
            border: 1px solid #dcdde1;
            border-radius: 5px;
            padding: 5px 10px;
            background-color: white;
        }
        QComboBox::drop-down {
            border: none;
            width: 20px;
        }
        QStatusBar {
            background-color: #f1f2f6;
            color: #2f3640;
        }
    """)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()