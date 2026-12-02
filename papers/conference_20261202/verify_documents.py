"""Audit the concise paper and supplement against the preserved review evidence."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import hashlib,json,re,subprocess,unicodedata
import markdown
from bs4 import BeautifulSoup
from lxml import etree

OUT=Path(__file__).resolve().parent
REVIEW=OUT.parent/'revision_20261129'
PRIOR=OUT.parent/'conference_20261201'
ROOT=OUT.parents[1]
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normal(t):
 t=unicodedata.normalize('NFKD',t).lower().replace('figure','fig').replace('fig.','fig')
 return ''.join(c for c in t if c.isalnum() or c in '.±/%')
def soup(p):return BeautifulSoup(markdown.markdown(p.read_text(),extensions=['tables']),'html.parser')
def cells(s):return [[normal(c.get_text()) for c in t.find_all(['td','th'])] for t in s.find_all('table')]
def bolds(s):return [[bool(c.find('strong')) for c in t.find_all(['td','th'])] for t in s.find_all('table')]
def present(a,b):
 if a in b:return True
 for cut in range(15,len(a)-14):
  start=b.find(a[:cut])
  if start>=0 and a[cut:] in b[start+cut:start+cut+12000]:return True
 return False

original=soup(REVIEW/'manuscript.md');main=soup(OUT/'manuscript.md');supp=soup(OUT/'supplementary.md')
old_tables=cells(original);mt=cells(main);st=cells(supp)
assert len(old_tables)==8 and len(mt)==5 and len(st)==4
mapping=[('main',0,1),('main',1,2),('main',2,4),('main',4,6),('supplement',0,0),('supplement',1,3),('supplement',2,5),('supplement',3,7)]
for location,index,old_index in mapping:
 new_soup=main if location=='main' else supp
 assert cells(new_soup)[index]==old_tables[old_index],(location,index)
 assert bolds(new_soup)[index]==bolds(original)[old_index]
# The concise diagnostic table is an exact row selection from the full table.
rows=original.find_all('table')[5].find_all('tr')
selected=[rows[0]]+[r for r in rows[1:] if 'Unseen Combination' in r.get_text()]
assert mt[3]==[normal(c.get_text()) for r in selected for c in r.find_all(['td','th'])]
old_refs=[p.get_text() for p in original.find_all('p') if re.match(r'^\[\d+\]',p.get_text())]
new_refs=[p.get_text() for p in main.find_all('p') if re.match(r'^\[\d+\]',p.get_text())]
assert old_refs==new_refs and len(new_refs)==12
for directory,filename in [(REVIEW,'original_snapshot_sha256.json'),(PRIOR,'prior_conference_sha256.json')]:
 manifest=json.loads((OUT/'evidence'/filename).read_text())
 assert all(sha(directory/name)==digest for name,digest in manifest.items()),filename

reports={};figure_names=[]
for stem,document_soup,expected_equations,bodyfile in [('manuscript',main,6,'manuscript.tex'),('supplementary',supp,0,'supplementary_body.tex')]:
 expected=cells(document_soup)
 with ZipFile(OUT/(stem+'.docx')) as z:
  doc=etree.fromstring(z.read('word/document.xml'))
  actual=[[normal(''.join(c.xpath('.//w:t/text()',namespaces=NS))) for c in t.xpath('.//w:tc',namespaces=NS)] for t in doc.xpath('.//w:tbl',namespaces=NS)]
  assert actual==expected,(stem,'Word tables')
  assert len(doc.xpath('.//m:oMathPara',namespaces=NS))==expected_equations
  assert not doc.xpath('.//m:t[text()="&"]',namespaces=NS)
  word=normal(' '.join(doc.xpath('.//w:t/text()',namespaces=NS)))
  rels=etree.fromstring(z.read('word/_rels/document.xml.rels'))
  images=[r for r in rels if r.get('Type','').endswith('/image')]
  assert len(images)==len(document_soup.find_all('img'))
  assert all(r.get('TargetMode')!='External' and 'word/'+r.get('Target') in z.namelist() for r in images)
 raw=subprocess.check_output(['pdftotext','-raw',str(OUT/(stem+'.pdf')),'-'],text=True)
 pdf=normal(raw)
 missing=[(i,c) for i,t in enumerate(expected) for c in t if c not in pdf]
 assert not missing,(stem,missing)
 expected_numbers=Counter(re.findall(r'(?<!\w)\d*\.\d+',' '.join(c.get_text() for t in document_soup.find_all('table') for c in t.find_all(['td','th']))))
 assert not(expected_numbers-Counter(re.findall(r'(?<!\w)\d*\.\d+',raw)))
 prose_count=0;missing=[]
 for p in document_soup.find_all('p'):
  text=p.get_text()
  if p.find('img') or '$' in text or re.match(r'^Table (?:[IVX]+|S\d+)\.',text):continue
  clean=normal(text)
  if len(clean)<40:continue
  for kind,rendered in [('PDF',pdf),('Word',word)]:
   if not all(present(a,rendered) for a in [clean[:80],clean[-80:]]):missing.append((kind,text[:100]))
  prose_count+=1
 assert not missing,(stem,missing)
 tex=(OUT/'latex'/bodyfile).read_text()
 assert tex.count('\\begin{equation}')==expected_equations
 figures=[i['src'] for i in document_soup.find_all('img')];figure_names+=figures
 for name in figures:assert sha(OUT/name)==sha(OUT/'latex/figures'/name)==sha(REVIEW/name)
 reports[stem]={'pages':len([p for p in raw.split('\f') if p.strip()]),'tables':len(expected),'table_cells_verified':sum(map(len,expected)),'embedded_figures':len(figures),'editable_display_equations':expected_equations,'prose_paragraph_anchors_verified':prose_count}
assert len(set(figure_names))==4
source_audit=json.loads((OUT/'evidence/source_independent_audit.json').read_text())
assert source_audit['passed'] and source_audit['tables_sha256']==sha(OUT/'evidence/source_verified_tables.json')
# Required qualifications remain in the main paper after stylistic editing.
text=(OUT/'manuscript.md').read_text()
for fact in ['Adapted LGF-MLTG leads both endpoints','Either branch alone has a lower mean','75.28%','65.54%','2.225 hours','without author verification','without a statistical-significance claim','affected-versus-unaffected sensor discrimination has not been established']:
 assert fact in text,fact
abstract=text.split('## Abstract\n\n')[1].split('\n\n**Index')[0]
def prose_words(path):
 s=path.read_text().split('## References')[0]
 s=re.sub(r'\$\$.*?\$\$',' ',s,flags=re.S)
 s='\n'.join(l for l in s.splitlines() if not l.startswith('|') and not l.startswith('!['))
 return len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b",s))
report={'passed':True,'writing_guide':'docs/论文写作技巧.docx','writing_guide_sha256':sha(ROOT/'docs/论文写作技巧.docx'),'scientific_basis':'papers/revision_20261129','original_review_unchanged':True,'prior_conference_unchanged':True,'original_tables_preserved_across_main_and_supplement':8,'additional_main_diagnostic_table':'exact subset of original Table V','original_figure_assets_preserved':4,'references_unchanged':12,'abstract_words':len(abstract.split()),'prior_prose_words':prose_words(PRIOR/'manuscript.md'),'main_prose_words':prose_words(OUT/'manuscript.md'),'critical_qualifications_retained':True,'new_experiments_run':False,'documents':reports,'artifacts':{str(p.relative_to(OUT)):sha(p) for p in [OUT/'manuscript.md',OUT/'manuscript.docx',OUT/'manuscript.pdf',OUT/'supplementary.md',OUT/'supplementary.docx',OUT/'supplementary.pdf',OUT/'latex/main.tex',OUT/'latex/manuscript.tex',OUT/'latex/supplementary.tex',OUT/'latex/supplementary_body.tex']}}
(OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
