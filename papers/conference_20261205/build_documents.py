"""Build the conference LaTeX project and editable Word manuscript.

Requirements: Python with markdown, beautifulsoup4, lxml, python-docx; Pandoc;
and a LaTeX installation with IEEEtran. Original review files are read-only.
"""
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString
from copy import deepcopy
import json
import os
import re
import shutil
import subprocess
import markdown
import argparse

OUT = Path(__file__).resolve().parent
LATEX = OUT/'latex'
PANDOC = os.environ.get('PANDOC','pandoc')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--supplement',action='store_true')
SUPPLEMENT=parser.parse_args().supplement
STEM='supplementary' if SUPPLEMENT else 'manuscript'
TEX_STEM='supplementary' if SUPPLEMENT else 'main'
BODY_STEM='supplementary_body' if SUPPLEMENT else 'manuscript'
SOURCE = (OUT/(STEM+'.md')).read_text()
MATH = []

def protect(m):
    MATH.append(m.group(0))
    return f'MATHPLACEHOLDER{len(MATH)-1}END'

protected = re.sub(r'\$\$[\s\S]*?\$\$|\$[^$\n]+\$',protect,SOURCE)
soup = BeautifulSoup(markdown.markdown(protected,extensions=['tables']),'html.parser')

def escape(s):
    chars = {'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}', '~':r'\textasciitilde{}','^':r'\textasciicircum{}','±':r'\(\pm\)','→':r'\(\rightarrow\)','−':r'\(-\)','λ':r'\(\lambda\)','γ':r'\(\gamma\)','µ':r'\(\mu\)','–':'--','—':'---','’':"'",'“':'``','”':"''",'⁻':'-','⁶':'6','α':r'\(\alpha\)','θ':r'\(\theta\)'}
    s=''.join(chars.get(c,c) for c in s)
    def restore(m):
        original=MATH[int(m.group(1))]
        if original.startswith('$$'):
            return '\n\\begin{equation}\n'+original[2:-2].strip()+'\n\\end{equation}\n'
        return original
    s=re.sub(r'MATHPLACEHOLDER(\d+)END',restore,s)
    if not SUPPLEMENT:s=re.sub(r'\[(\d+)\]',lambda m:r'\cite{ref'+m.group(1)+'}',s)
    # Long commit IDs should wrap without changing the pinned value.
    s=s.replace('ddbe6af03b69677a8bf7084895dbdadeaa22cb57',r'\nolinkurl{ddbe6af03b69677a8bf7084895dbdadeaa22cb57}')
    return s

def inline(node):
    if isinstance(node,NavigableString): return escape(str(node))
    content=''.join(inline(c) for c in node.children)
    if node.name in ['strong','b']: return r'\textbf{'+content+'}'
    if node.name in ['em','i']: return r'\emph{'+content+'}'
    if node.name=='br': return r'\\'+'\n'
    if node.name=='a': return r'\href{'+node.get('href','')+'}{'+content+'}'
    if node.name=='code': return r'\texttt{'+content+'}'
    return content

def table_tex(table,caption):
    rows=table.find_all('tr')
    n=len(rows[0].find_all(['td','th']))
    relation=caption is None
    if relation:
        widths=[r'p{.25\columnwidth}',r'p{.36\columnwidth}',r'p{.29\columnwidth}']
        lines=[r'\begin{center}',r'\footnotesize',r'\setlength{\tabcolsep}{2pt}',r'\begin{tabular}{@{}'+''.join(widths)+r'@{}}',r'\toprule']
    else:
        # Keep Roman table numbering aligned with the source manuscript.
        caption=re.sub(r'^Table (?:[IVX]+|S\d+)\.\s*','',caption)
        widths='l'+('c'*(n-1))
        if 'P2 validation results' in caption: widths=r'lp{1.8in}cccc'
        lines=[r'\begin{table*}[!htbp]' if SUPPLEMENT else r'\begin{table*}[!t]',r'\caption{'+escape(caption)+'}',r'\centering',r'\fontsize{8.5}{10}\selectfont',r'\renewcommand{\arraystretch}{1.15}',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}'+widths+r'@{}}',r'\toprule']
    for row_i,row in enumerate(rows):
        cells=[]
        for cell in row.find_all(['td','th']):
            value=inline(cell)
            if row_i==0:
                value=r'\textbf{'+value+'}'
                for phrase in ['Seen Degradation','Unseen Combination','Avg. Robustness','Time Shift','Mean time (h)','Mean training + validation (h)','Epochs, seeds 0--4']:
                    if phrase in value:
                        parts={'Seen Degradation':['Seen','Degradation'],'Unseen Combination':['Unseen','Combination'],'Avg. Robustness':['Avg.','Robustness'],'Time Shift':['Time','Shift'],'Mean time (h)':['Mean time','(h)'],'Mean training + validation (h)':['Mean training +','validation (h)'],'Epochs, seeds 0--4':['Epochs,','seeds 0--4']}[phrase]
                        value=r'\shortstack{'+r'\\'.join(r'\textbf{'+x+'}' for x in parts)+'}'
            elif '±' in cell.get_text():
                mean,sd=[x.strip() for x in cell.get_text().split('±')]
                value=r'\shortstack{'+escape(mean)+r'\\$\pm$ '+escape(sd)+'}'
                if cell.find('strong'): value=r'\bfseries '+value
            cells.append(value)
        lines.append(' & '.join(cells)+r' \\')
        if row_i==0:lines.append(r'\midrule')
    lines.extend([r'\bottomrule',r'\end{tabular}' if relation else r'\end{tabular*}',r'\end{center}' if relation else r'\end{table*}'])
    return '\n'.join(lines)

parts=[]
caption=None
references=False
skip_author=False
nodes=[x for x in soup.children if not isinstance(x,NavigableString)]
i=0
while i<len(nodes):
    node=nodes[i]; txt=node.get_text()
    if node.name=='h1': i+=2;continue # title and author paragraph handled by main.tex
    if node.name=='h2':
        if txt=='Abstract':
            parts.append('\\begin{abstract}\n'+inline(nodes[i+1])+'\n\\end{abstract}')
            i+=2;continue
        if txt=='References':
            parts.append(r'\begin{thebibliography}{12}')
            references=True
        else:
            if txt=='IV. Conclusions':parts.append(r'\FloatBarrier'+'\n'+r'\balance')
            parts.append(r'\section{'+escape(re.sub(r'^[IVX]+\.\s*','',txt))+'}')
    elif node.name=='h3':
        parts.append(r'\subsection{'+escape(re.sub(r'^[A-Z]\.\s*','',txt))+'}')
    elif txt.startswith('Index terms:'):
        parts.append(r'\begin{IEEEkeywords}'+escape(txt.split(':',1)[1].strip())+r'\end{IEEEkeywords}')
    elif node.name=='p' and re.match(r'^Table (?:[IVX]+|S\d+)\.',txt):
        caption=txt
    elif node.name=='table':
        parts.append(table_tex(node,caption));caption=None
    elif node.name=='p' and node.find('img'):
        img=node.img['src'];cap=nodes[i+1].get_text()
        cap=re.sub(r'^Figure S?\d+\.\s*','',cap)
        wide=img!='input_validation.png' or SUPPLEMENT
        env='figure*' if wide else 'figure'
        width=(r'4.2in' if SUPPLEMENT and img=='input_validation.png' else (r'0.85\textwidth' if SUPPLEMENT else (r'\textwidth' if wide else r'\columnwidth')))
        parts.append('\\begin{'+env+'}[!t]\n\\centering\n\\includegraphics[width='+width+']{figures/'+img+'}\n\\caption{'+escape(cap)+'}\n\\end{'+env+'}')
        i+=1
    elif node.name=='ul':
        parts.append('\\begin{itemize}\n'+'\n'.join('\\item '+inline(li) for li in node.find_all('li',recursive=False))+'\n\\end{itemize}')
    elif references and node.name=='p':
        refnum=re.match(r'\[(\d+)\]',txt).group(1)
        latex=inline(node)
        latex=re.sub(r'^\\cite\{ref\d+\}\s*','',latex)
        parts.append('\\bibitem{ref'+refnum+'} '+latex)
    else:parts.append(inline(node))
    i+=1
if references:parts.append(r'\end{thebibliography}')
body_tex='\n\n'.join(parts)+'\n'
if not SUPPLEMENT:
    # The compact input ablation fits one column after removing two main tables.
    input_table=next(b for b in re.findall(r'\\begin\{table\*\}[\s\S]*?\\end\{table\*\}',body_tex) if 'P2 input-study test' in b)
    compact=input_table.replace('table*','table').replace(r'\textwidth',r'\columnwidth')
    body_tex=body_tex.replace(input_table,compact)
    # Make wide result floats eligible as the experiment section begins,
    # avoiding a queue of result-only pages after all discussion has ended.
    floats=re.findall(r'\\begin\{(?:table|figure)\*\}[\s\S]*?\\end\{(?:table|figure)\*\}',body_tex)
    for block in floats:body_tex=body_tex.replace(block,'')
    anchor=r'\section{Experiments and Discussion}'
    body_tex=body_tex.replace(anchor,'\n\n'.join(floats)+'\n\n'+anchor)
(LATEX/(BODY_STEM+'.tex')).write_text(body_tex)
preamble=r'''% English conference version; content frozen to the 29 November 2026 review.
% Compile: pdflatex main.tex (twice). No bibliography tool is required.
\documentclass[conference,letterpaper]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx,booktabs,array,balance,placeins}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={Graph Learning with Quality and Consistency Awareness for Safety Risk Identification},pdfauthor={Wu Zhou, Yuxiang Wang, Jisheng Qin, Zijie Liu and Ruibing Zhao}}
\urlstyle{same}
\interdisplaylinepenalty=2500
\setlength{\emergencystretch}{1em}
\title{Graph Learning with Quality and Consistency Awareness for Safety Risk Identification}
\author{\IEEEauthorblockN{Wu Zhou, Yuxiang Wang, Jisheng Qin\textsuperscript{*}, Zijie Liu and Ruibing Zhao}
\IEEEauthorblockA{School of Artificial Intelligence, Chuzhou University, Chuzhou, Anhui, China\\
Corresponding author: jisheng.qin@chzu.edu.cn}}
\begin{document}
\maketitle
\input{manuscript.tex}
\end{document}
'''
if SUPPLEMENT:
    preamble=preamble.replace('[conference,letterpaper]','[conference,letterpaper,onecolumn]')
    preamble=preamble.replace(r'\title{Graph',r'\title{Supplementary Material: Graph')
    preamble=preamble.replace('pdftitle={Graph','pdftitle={Supplementary Material: Graph')
    preamble=preamble.replace(r'\input{manuscript.tex}',r'\renewcommand{\thetable}{S\arabic{table}}'+'\n'+r'\renewcommand{\thefigure}{S\arabic{figure}}'+'\n'+r'\input{supplementary_body.tex}')
(LATEX/(TEX_STEM+'.tex')).write_text(preamble)
# Pandoc keeps all equations, text, and table cells editable in Word.
pandoc_options = ['--data-dir='+os.environ['PANDOC_DATA_DIR']] if os.environ.get('PANDOC_DATA_DIR') else []
if os.environ.get('PANDOC_DATA_DIR'):
    from zipfile import ZipFile, ZIP_DEFLATED
    reference = OUT/'reference.docx'
    reference_data = Path(os.environ['PANDOC_DATA_DIR'])/'docx'
    with ZipFile(reference,'w',ZIP_DEFLATED) as archive:
        for path in reference_data.rglob('*'):
            if path.is_file(): archive.write(path,str(path.relative_to(reference_data)))
    pandoc_options += ['--reference-doc='+str(reference)]
subprocess.run([PANDOC,*pandoc_options,'--from=markdown+tex_math_dollars-implicit_figures','--to=docx','--resource-path='+str(OUT),'--output='+str(OUT/(STEM+'.docx'))],input=SOURCE.replace('<br>\n','  \n').replace('<br>','  \n'),text=True,check=True)
if os.environ.get('PANDOC_DATA_DIR'):reference.unlink()

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

doc=Document(OUT/(STEM+'.docx'))
# Pandoc emits ampersand alignment tokens inside equation arrays; LibreOffice
# displays those tokens literally. Centered rows preserve the equations in both
# Word and LibreOffice without exposing TeX alignment syntax.
for token in doc._element.xpath('.//m:eqArr//m:r[m:t="&"]'):
    token.getparent().remove(token)
for style in doc.styles:
    if style.type in (1,2):
        style.font.name='Times New Roman'
        style.font.size=Pt(10)
        style.font.color.rgb=RGBColor(0,0,0)
        if style.type==1:
            style.paragraph_format.space_after=Pt(0)
            style.paragraph_format.line_spacing=1
normal=doc.styles['Normal']
normal.paragraph_format.first_line_indent=Inches(.14)
for name in ['Body Text','First Paragraph']:
    if name in doc.styles:
        doc.styles[name].paragraph_format.first_line_indent=Inches(.14)
for name in ['Heading 1','Heading 2','Heading 3']:
    doc.styles[name].paragraph_format.keep_with_next=True
    doc.styles[name].paragraph_format.first_line_indent=Pt(0)
    doc.styles[name].paragraph_format.space_before=Pt(8)
    doc.styles[name].paragraph_format.space_after=Pt(4)
doc.styles['Heading 2'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
doc.styles['Heading 2'].font.bold=False
doc.styles['Heading 3'].font.italic=True
doc.styles['Heading 3'].font.bold=False

# A continuous section defines the layout of the content preceding it.
def properties(columns):
    pr=OxmlElement('w:sectPr')
    typ=OxmlElement('w:type');typ.set(qn('w:val'),'continuous');pr.append(typ)
    size=OxmlElement('w:pgSz');size.set(qn('w:w'),'12240');size.set(qn('w:h'),'15840');pr.append(size)
    mar=OxmlElement('w:pgMar')
    for k,v in dict(top=1080,bottom=1440,left=900,right=900,header=360,footer=360,gutter=0).items():mar.set(qn('w:'+k),str(v))
    pr.append(mar)
    cols=OxmlElement('w:cols');cols.set(qn('w:num'),str(1 if SUPPLEMENT else columns));cols.set(qn('w:space'),'360');pr.append(cols)
    return pr

def section_break(after,columns):
    p=OxmlElement('w:p');ppr=OxmlElement('w:pPr')
    spacing=OxmlElement('w:spacing');spacing.set(qn('w:before'),'0');spacing.set(qn('w:after'),'0');spacing.set(qn('w:line'),'20');spacing.set(qn('w:lineRule'),'exact');ppr.append(spacing)
    ppr.append(properties(columns));p.append(ppr);after.addnext(p)
    return p

body=doc._element.body
original=list(body)
# Full-width title and author block, followed by two-column prose.
paragraphs=doc.paragraphs
paragraphs[0].style=doc.styles['Title']
paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.CENTER
paragraphs[0].paragraph_format.first_line_indent=Pt(0)
for run in paragraphs[0].runs:run.font.size=Pt(22);run.font.bold=False
paragraphs[1].alignment=WD_ALIGN_PARAGRAPH.CENTER
paragraphs[1].paragraph_format.first_line_indent=Pt(0)
paragraphs[1].paragraph_format.space_after=Pt(10)
section_break(paragraphs[1]._p,1)
# Tables use full-width sections, preserving readable numeric columns.
for table in doc.tables:
    element=table._tbl
    before=element.getprevious()
    # Include the table caption in its full-width section.
    if before is not None and ''.join(before.itertext()).startswith('Table '):
        before=before.getprevious()
    section_break(before,2)
    section_break(element,1)
    table.autofit=False
    count=len(table.columns)
    available=7.25
    if count==7: widths=[1.85]+[.90]*6
    elif count==6:
        first=table.cell(0,0).text
        widths=[.40,2.35,1.0,1.0,.75,.75] if first=='Group' else [1.72,1.53,1.0,1.0,1.0,1.0]
    elif count==4: widths=[2.8,1.48,1.48,1.49]
    else: widths=[1.8,2.9,2.55]
    for col,width in zip(table.columns,widths):col.width=Inches(width)
    for row_i,row in enumerate(table.rows):
        rowpr=row._tr.get_or_add_trPr();rowpr.append(OxmlElement('w:cantSplit'))
        if row_i==0:rowpr.append(OxmlElement('w:tblHeader'))
        for cell,width in zip(row.cells,widths):
            cell.width=Inches(width)
            for p in cell.paragraphs:
                p.paragraph_format.first_line_indent=Pt(0)
                p.paragraph_format.space_after=Pt(3)
                p.paragraph_format.space_before=Pt(3)
                p.paragraph_format.keep_with_next=row_i<len(table.rows)-1
                for run in p.runs:run.font.size=Pt(8)
    # Plain black rules and no decorative shading.
    pr=table._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for side in ['top','bottom','insideH']:
        edge=OxmlElement('w:'+side);edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'4');edge.set(qn('w:color'),'777777');borders.append(edge)
    pr.append(borders)

for p in doc.paragraphs:
    if p.text.startswith('Table '):
        p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.keep_with_next=True
        p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(4)
        for run in p.runs:run.font.size=Pt(9)
    if p.text.startswith('Figure '):
        p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.space_after=Pt(6)
        for run in p.runs:run.font.size=Pt(9)
    if p._p.xpath('.//w:drawing'):
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.keep_with_next=True
        section_break(p._p.getprevious(),2)
        # Figure caption travels with its image in the same one-column section.
        cap=p._p.getnext();section_break(cap,1)
    if p._p.xpath('.//m:oMathPara'):
        p.paragraph_format.first_line_indent=Pt(0)
        p.paragraph_format.space_before=Pt(4);p.paragraph_format.space_after=Pt(4)
    if p.text.startswith('['):
        p.paragraph_format.first_line_indent=Inches(-.22);p.paragraph_format.left_indent=Inches(.22)
        for run in p.runs:run.font.size=Pt(8)
for index,shape in enumerate(doc.inline_shapes):
    ratio=shape.height/shape.width
    shape.width=Inches(4.4 if SUPPLEMENT and index==0 else 7.0);shape.height=round(shape.width*ratio)
# Replace final section geometry with the main two-column format.
last=body.find(qn('w:sectPr'))
if last is not None:body.remove(last)
body.append(properties(2))
doc.core_properties.title='Graph Learning with Quality and Consistency Awareness for Safety Risk Identification'
if SUPPLEMENT:doc.core_properties.title='Supplementary Material: '+doc.core_properties.title
doc.core_properties.author='Wu Zhou; Yuxiang Wang; Jisheng Qin; Zijie Liu; Ruibing Zhao'
doc.core_properties.subject='English conference revision guided by the writing document; evidence from 29 November 2026'
doc.save(OUT/(STEM+'.docx'))
print(f'Created {STEM} LaTeX sources and editable Word document.')
