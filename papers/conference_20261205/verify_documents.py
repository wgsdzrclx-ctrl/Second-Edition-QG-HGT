"""Check the selected evidence, deleted content, editable Word, and PDF outputs."""
from pathlib import Path
from zipfile import ZipFile
import re,json,hashlib,subprocess,unicodedata
import markdown
from bs4 import BeautifulSoup
from lxml import etree
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];OLD=OUT.parent/'conference_20261202'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normal(s):return ''.join(c for c in unicodedata.normalize('NFKD',s).lower() if c.isalnum() or c in '.±/%')
def tables(path):
 soup=BeautifulSoup(markdown.markdown(path.read_text(),extensions=['tables']),'html.parser')
 return [[[c.get_text().strip() for c in r.find_all(['td','th'])] for r in t.find_all('tr')] for t in soup.find_all('table')]
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
report={'passed':True,'new_experiments_run':False,'main_tables_removed':['IV','V'],'excluded_comparator':'LGF-MLTG','documents':{}}
for stem,count,figs,eqs in [('manuscript',3,1,6),('supplementary',4,2,0)]:
 text=(OUT/(stem+'.md')).read_text();old=tables(OLD/(stem+'.md'))[:count]
 expected=[[r for r in t if not any('LGF-MLTG' in c for c in r)] for t in old]
 actual=tables(OUT/(stem+'.md'));assert actual==expected,(stem,'retained numeric evidence changed')
 assert not re.search(r'LGF|MLTG|\[12\]|Table IV\.|Table V\.|Figure S3',text)
 pdf=subprocess.check_output(['pdftotext','-raw',str(OUT/(stem+'.pdf')),'-'],text=True)
 assert not re.search(r'LGF|MLTG',pdf)
 with ZipFile(OUT/(stem+'.docx')) as z:
  doc=etree.fromstring(z.read('word/document.xml'))
  wt=[[[ ''.join(c.xpath('.//w:t/text()',namespaces=ns)).strip() for c in r.xpath('./w:tc',namespaces=ns)] for r in t.xpath('./w:tr',namespaces=ns)] for t in doc.xpath('.//w:tbl',namespaces=ns)]
  assert wt==actual,(stem,'Word tables')
  assert len(doc.xpath('.//m:oMathPara',namespaces=ns))==eqs
  assert not doc.xpath('.//m:t[text()="&"]',namespaces=ns)
  assert len(doc.xpath('.//w:drawing',namespaces=ns))==figs
  assert not re.search(r'LGF|MLTG',' '.join(doc.xpath('.//w:t/text()',namespaces=ns)))
 for t in actual:
  for r in t:
   for c in r:assert normal(c) in normal(pdf),(stem,c)
 if stem=='manuscript':
  refs=re.findall(r'^\[\d+\].*',text,re.M);assert len(refs)==11
  assert refs==re.findall(r'^\[\d+\].*',(OLD/(stem+'.md')).read_text(),re.M)[:11]
 report['documents'][stem]={'pdf_pages':len([p for p in pdf.split('\f') if p.strip()]),'tables':count,'verified_cells':sum(len(r) for t in actual for r in t),'figures':figs,'editable_display_equations':eqs}
manifest=json.loads((OUT/'evidence/preserved_versions_sha256.json').read_text());assert all(sha(ROOT/p)==h for p,h in manifest.items())
report['historical_versions_unchanged']=True
sources=json.loads((OUT/'evidence/robustness_source_sha256.json').read_text());assert all(sha(ROOT/p)==h for p,h in sources.items())
data=json.loads((OUT/'evidence/robustness_plot_data.json').read_text());assert set(data)=={'cnn','gcn_id','hgt_id','gnn_tam','qc_full'}
for p in sources:
 record=json.loads((ROOT/p).read_text());kind=Path(p).parts[-3];seed=record['seed']
 for scenario,values in data[kind].items():assert values[seed]==record['evaluations'][scenario]['macro_f1']
report['robustness_curve_values_verified']=200
report['artifacts']={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.pdf','.docx','.zip']}
(OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
